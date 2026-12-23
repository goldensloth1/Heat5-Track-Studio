"""NR2003 .cam TV cameras ("MACT" files).

Layout, settled 2026-12-23 on the 67 camera files of 51 downloaded tracks (every one fits to the byte):
    char[4] "MACT", u32 version (2), u32 size of everything after these 12 bytes (0 - 6 padding bytes follow it)
    three camera sets (TV1, TV2 and a third one), each  u32 n  +  n records of 57 bytes:
        f32 dlong, f32 dlat, f32 height above the surface,
        f32 switch-in offset (< 0: metres before the camera where the picture cuts to it),
        u32 kind   0 = follows the cars (1,031 of the 1,271 records), 1 = a fixed picture, zoom 1.0 (83),
                   2 = in the third set but for one record (157; Detroit's five stand evenly round the lap, all alike),
        3 f32 zoom values, 4 f32 and 2 f32 (aim values, not worked out; the last two are 0 on all but ten records),
        u8 flag (1 on most of the third set)
    88 bytes: two records of nine f32 and one of four (not worked out).
What the third set is for is not proven by the files; it is read as the third set and nothing more.

Until 1.0.4 the records were found by a signature scan (they are not 4-byte aligned). That lost every camera of kind 1 or 2
and every camera before the start line (dlong < 0), cut or joined the sets wherever the dlong happened to drop, and so
gave most files other sets than they hold (Detroit: 11 + 10 for its 12 + 12 + 5).
The scan is kept for a file that does not fit the layout (another version); `info` says which reading was used."""
import math
import struct

RECORD = struct.Struct("<4fI9fB")          # 57 bytes
TAIL = 88
SETS = 3


def _records(buf):
    """The camera sets as lists of raw records, or None when the file is not laid out as described above."""
    if len(buf) < 12 + SETS * 4 or buf[:4] != b"MACT":
        return None
    version, size = struct.unpack_from("<II", buf, 4)
    end = 12 + size
    if version != 2 or end > len(buf):
        return None
    o, sets = 12, []
    for _ in range(SETS):
        if o + 4 > end:
            return None
        n, = struct.unpack_from("<I", buf, o)
        o += 4
        if o + n * RECORD.size > end:
            return None
        sets.append([RECORD.unpack_from(buf, o + i * RECORD.size) for i in range(n)])
        o += n * RECORD.size
    if end - o != TAIL:
        return None
    return sets


def _scan(buf, lap):
    """The reader up to 1.0.4: records found by their signature (dlong, dlat, height, switch-in < 0, 0, three zooms)."""
    hits = []
    o = 16
    while o + 32 <= len(buf):
        a, b, c, e, z, s1, s2, s3 = struct.unpack_from("<8f", buf, o)
        if (0 <= a <= lap + 50 and abs(b) < 200 and 0.3 < c < 120 and -2000 < e < 0 and z == 0.0
                and 0 < s1 <= 1 and 0 < s2 <= 1 and 0 < s3 <= 1):
            hits.append(dict(dlong=a % lap, dlat=b, height=c, switch=e, zoom=s1, kind=0))
            o += 32
        else:
            o += 1
    sets, cur = [], []
    for h in hits:
        if cur and h["dlong"] < cur[-1]["dlong"] - 1.0:
            sets.append(cur); cur = []
        cur.append(h)
    if cur:
        sets.append(cur)
    return sets


def read_cam(buf, lap, info=None):
    """-> the file's camera sets in file order (TV1, TV2, the third set; a set may be empty), each a list of
    dict(dlong (wrapped into the lap), dlat, height, switch, zoom, kind).  [] when it is not a camera file.
    info (a dict, optional) receives layout = 'records' | 'scan', version, and skipped = records whose values are not
    numbers."""
    info = {} if info is None else info
    buf = bytes(buf)
    if buf[:4] != b"MACT":
        return []
    info["version"] = struct.unpack_from("<I", buf, 4)[0] if len(buf) >= 8 else None
    info["skipped"] = 0
    raw = _records(buf)
    if raw is None:
        info["layout"] = "scan"
        return _scan(buf, lap)
    info["layout"] = "records"
    sets = []
    for recs in raw:
        cams = []
        for r in recs:
            dlong, dlat, height, switch, kind, zoom = r[0], r[1], r[2], r[3], r[4], r[5]
            if not all(math.isfinite(v) for v in (dlong, dlat, height, switch, zoom)):
                info["skipped"] += 1
                continue
            cams.append(dict(dlong=dlong % lap, dlat=dlat, height=height, switch=switch, zoom=zoom, kind=kind))
        sets.append(cams)
    return sets
