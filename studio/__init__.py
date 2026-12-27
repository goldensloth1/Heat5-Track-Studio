"""Heat 5 Track Studio. The version is version.txt in the studio folder (the launcher's updater compares it with the newest
GitHub release)."""
import os as _os

_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))


def _version(folder=_ROOT):
    try:
        with open(_os.path.join(folder, "version.txt"), encoding="utf-8") as f:
            return f.read().strip() or "dev"
    except OSError:
        return "dev"


def finish_update(root=_ROOT):
    """The updater of 1.0.0 - 1.0.18 broke off when the studio was started with the exe: studio/ and setup/ were new, the exe was gone
    (renamed to .old) and version.txt old. Release zips carry the files of the top folder in setup/root/ as well: put them in place."""
    src = _os.path.join(root, "setup", "root")
    new, old = _version(src), _version(root)
    if new == "dev" or old == "dev" or _os.path.exists(_os.path.join(root, ".git")):
        return False
    try:
        if tuple(map(int, new.split("."))) <= tuple(map(int, old.split("."))):
            return False
        for n in sorted(_os.listdir(src), key=lambda n: n == "version.txt"):          # version.txt last
            with open(_os.path.join(src, n), "rb") as f:
                data = f.read()
            dst = _os.path.join(root, n)
            try:
                with open(dst, "rb") as f:
                    if f.read() == data:
                        continue
            except OSError:
                pass
            with open(dst + ".new", "wb") as f:
                f.write(data)
            try:
                _os.replace(dst + ".new", dst)
            except OSError:                                   # a running exe: it can be renamed, not replaced
                _os.replace(dst, dst + ".old")
                _os.replace(dst + ".new", dst)
        return True
    except (OSError, ValueError):                             # never in the way of the start
        return False


finish_update()


__version__ = _version()
