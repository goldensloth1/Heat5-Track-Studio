"""Papyrus track.ini: `[ section ]` headers (spaces inside the brackets), `key = value ; comment`.

The text is Windows ANSI (code page 1252), not Latin-1: Nazareth's `track_name = Nazareth Speedway\x99 WKC` is a trade mark
sign. The two differ only in the bytes 0x80 - 0x9F; read as Latin-1 that byte became the control character U+0099, which
went into the project's name and from there into the built track's own files (none of the 54 track.ini files looked at is
UTF-8; 35 hold bytes above 0x7F)."""
import re

# bytes 0x80 - 0x9F as code page 1252 has them; the five it leaves undefined stay what Latin-1 makes of them
_CP1252 = {b: bytes([b]).decode("cp1252") for b in range(0x80, 0xA0) if b not in (0x81, 0x8D, 0x8F, 0x90, 0x9D)}


def decode(raw):
    """track.ini bytes -> text (never fails)."""
    return bytes(raw).decode("latin-1").translate(_CP1252)


def read_text(path):
    with open(path, "rb") as f:
        return decode(f.read())


def parse(text):
    out, sec = {}, "_"
    for raw in text.splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        m = re.match(r"^\[\s*(.*?)\s*\]$", line)
        if m:
            sec = m.group(1).strip().lower()
            out.setdefault(sec, {})
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            out.setdefault(sec, {})[k.strip().lower()] = v.strip()
    return out


def floats(v):
    try:
        return [float(x) for x in v.split()]
    except (ValueError, AttributeError):
        return None


def num(sec, key, default=None):
    v = floats(sec.get(key, "")) if sec else None
    return v[0] if v else default


def stalls(sec, prefix="stall_"):
    """`stall_N = dlong dlat height` entries in index order."""
    rows = []
    for k, v in sec.items():
        m = re.match(re.escape(prefix) + r"(\d+)$", k)
        if m:
            f = floats(v)
            if f:
                rows.append((int(m.group(1)), f))
    return [f for _, f in sorted(rows)]
