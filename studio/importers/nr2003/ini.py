"""Papyrus track.ini: `[ section ]` headers (spaces inside the brackets), `key = value ; comment`."""
import re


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
