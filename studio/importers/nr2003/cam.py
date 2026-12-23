"""NR2003 .cam TV cameras ("MACT" files). Records are variable-length and not 4-byte aligned, so they're found by their
signature: float32 dlong, dlat, height, switch-in offset (< 0, m before the camera), 0, then three zoom values in (0, 1].
A new TV set starts where dlong drops back (Detroit: 11 + 10 cameras)."""
import struct


def read_cam(buf, lap):
    if buf[:4] != b"MACT":
        return []
    hits = []
    o = 16
    while o + 32 <= len(buf):
        a, b, c, e, z, s1, s2, s3 = struct.unpack_from("<8f", buf, o)
        if (0 <= a <= lap + 50 and abs(b) < 200 and 0.3 < c < 120 and -2000 < e < 0 and z == 0.0
                and 0 < s1 <= 1 and 0 < s2 <= 1 and 0 < s3 <= 1):
            hits.append(dict(dlong=a % lap, dlat=b, height=c, switch=e, zoom=s1))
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
