"""Small file helpers: atomic writes (temp + rename, so a crash never leaves half a file), JSON in/out."""
import json
import os
import tempfile


def atomic_write(path, data: bytes):
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def write_json(path, obj, indent=None):
    atomic_write(path, json.dumps(obj, indent=indent, ensure_ascii=False, separators=None if indent else (",", ":")).encode("utf-8"))


def read_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))
