"""Small file helpers: atomic writes (temp + rename, so a crash never leaves half a file), JSON in/out."""
import json
import os
import tempfile
import time


def replace(tmp, path, wait=4.0):
    """os.replace that waits a moment for a file OneDrive, an antivirus or the Explorer preview holds open"""
    end = time.time() + wait
    while True:
        try:
            return os.replace(tmp, path)
        except PermissionError as e:
            if time.time() > end:
                raise PermissionError(f"{path} is in use by another program (OneDrive, an antivirus, the game or the mod manager): "
                                      "close it and try again") from e
            time.sleep(0.2)


def atomic_write(path, data: bytes):
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        replace(tmp, path)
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
