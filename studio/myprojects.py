"""The projects list of the home page: one damaged project never hides the others, and projects that are in another Track Studio
folder on this PC (projects live in the studio's own folder: a freshly downloaded copy starts without them) can be brought over."""
import json
import os
import shutil

from . import paths
from .core.fsutil import atomic_write, read_json, write_json
from .core.project import SCHEMA, now

PARTS = ("scene.json", "track.json")
SKIP = {"node_modules", "appdata", "$recycle.bin", "windows", "runtime", "work", "studio", "setup"}


def _dict(x):
    return x if isinstance(x, dict) else {}


def _text(x):
    return x if isinstance(x, str) else ""


def header(folder, repair=True):
    """project.json of a project, None when the folder holds none. A file that can't be read (the PC went off while it was written)
    is written anew when the track itself is still there; the damaged one is kept as project.json.damaged"""
    p = os.path.join(folder, "project.json")
    if not os.path.isfile(p):
        return None
    try:
        h = read_json(p)
        if isinstance(h, dict):
            return h
    except OSError:
        return {"broken": "it can't be read (is it open in another program?)"}
    except ValueError:
        pass
    if not all(os.path.isfile(os.path.join(folder, n)) or os.path.isfile(os.path.join(folder, "source", n)) for n in PARTS):
        return {"broken": "its files are damaged"}
    h = {"schema": SCHEMA, "id": os.path.basename(folder), "name": os.path.basename(folder), "created": now(), "modified": now(), "source": {}}
    try:                                                     # saved by an editor with a byte order mark or in another encoding
        with open(p, "rb") as f:
            raw = f.read()
        for enc in ("utf-8-sig", "cp1252"):
            try:
                d = json.loads(raw.decode(enc))
            except ValueError:
                continue
            if isinstance(d, dict):
                h = d
                break
        if repair:
            atomic_write(p + ".damaged", raw)
            write_json(p, h, indent=1)
    except OSError:
        pass
    return h


def cards(root, is_open=(), built=lambda folder: False):
    out = []
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return out
    for n in names:
        f = os.path.join(root, n)
        try:
            h = header(f, repair=n not in is_open)
            if h is None:
                continue
            out.append({"id": n, "name": _text(h.get("name")) or n, "schema": h.get("schema"), "source": _dict(h.get("source")),
                        "created": _text(h.get("created")), "modified": _text(h.get("modified")), "open": n in is_open,
                        "thumb": os.path.exists(os.path.join(f, "cache", "thumb.png")), "built": built(f), "broken": h.get("broken") or ""})
        except Exception as e:                               # whatever is wrong with this one, the others are shown
            out.append({"id": n, "name": n, "schema": None, "source": {}, "created": "", "modified": "", "open": False, "thumb": False,
                        "built": False, "broken": f"{type(e).__name__}: {e}"})
    out.sort(key=lambda c: c["modified"], reverse=True)
    return out


# ---------------------------------------------------------------- projects in other studio folders
def _list_file():
    return os.path.join(paths.APP_DIR, "studio_folders.json")


def _known():
    try:
        d = read_json(_list_file())
    except (OSError, ValueError):
        d = None
    return [x for x in d if isinstance(x, str)] if isinstance(d, list) else []


def remember():
    """At every start: where this studio is, so that a later copy finds its projects"""
    me = paths.STUDIO_ROOT
    k = _known()
    if me not in k:
        try:
            write_json(_list_file(), (k + [me])[-30:])
        except OSError:
            pass


def _same(a, b):
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def projects_in(folder):
    """The projects folder meant by a folder the user picked: a studio folder, its projects folder or one project"""
    folder = os.path.abspath(folder)
    for f in (os.path.join(folder, "projects"), folder, os.path.join(folder, "Heat 5 Track Studio", "projects"), os.path.dirname(folder)):
        if f == os.path.dirname(folder) and not os.path.isfile(os.path.join(folder, "project.json")):
            continue
        try:
            if any(os.path.isfile(os.path.join(f, n, "project.json")) for n in os.listdir(f)):
                return f
        except OSError:
            pass
    return ""


def _is_studio(f):
    """A Heat 5 Track Studio with projects (the NASCAR 26 one looks the same but has no studio/h5)"""
    return os.path.isdir(os.path.join(f, "projects")) and os.path.isdir(os.path.join(f, "studio", "h5"))


def _candidates():
    home = os.path.expanduser("~")
    up = os.path.dirname(paths.STUDIO_ROOT)
    tops = [up, os.path.dirname(up)] + [os.path.join(b, d) for b in (home, os.path.join(home, "OneDrive")) for d in ("Desktop", "Downloads", "Documents")]
    out = list(_known())
    for top in dict.fromkeys(tops):
        level = [top]
        for _ in range(3):
            nxt = []
            for d in level[:400]:
                if _is_studio(d):
                    out.append(d)
                    continue
                try:
                    with os.scandir(d) as it:
                        nxt += [e.path for e in it if e.is_dir(follow_symlinks=False) and e.name.lower() not in SKIP and e.name[:1] != "."]
                except OSError:
                    pass
            level = nxt
    return out


def others(mine, folder=None):
    """[{folder, projects: [{id, name, modified, have}]}] of the other studio folders on this PC (or of the picked one)"""
    have = {(c["name"], c["created"]) for c in cards(mine)}
    out, seen = [], [mine]
    for f in ([folder] if folder else _candidates()):
        pd = projects_in(f) if folder else os.path.join(f, "projects")
        if not pd or any(_same(pd, s) for s in seen):
            continue
        up = os.path.dirname(pd)
        if os.path.isdir(os.path.join(up, "studio")) and not _is_studio(up):      # another game's studio
            continue
        seen.append(pd)
        ps = [{"id": c["id"], "name": c["name"], "modified": c["modified"], "have": (c["name"], c["created"]) in have}
              for c in _peek(pd)]
        if ps:
            out.append({"folder": pd, "projects": ps})
    return out


def _peek(pd):
    """cards() that changes nothing in a folder that isn't ours"""
    out = []
    try:
        names = sorted(os.listdir(pd))
    except OSError:
        return out
    for n in names:
        h = header(os.path.join(pd, n), repair=False)
        if h and not h.get("broken") and h.get("schema") == SCHEMA:
            out.append({"id": n, "name": _text(h.get("name")) or n, "created": _text(h.get("created")), "modified": _text(h.get("modified"))})
    return sorted(out, key=lambda c: c["modified"], reverse=True)


def bring(src_root, ids, mine, log=print):
    """Copies projects into this studio (the originals stay as they are). -> the new ids"""
    done = []
    os.makedirs(mine, exist_ok=True)
    known = {c["id"] for c in _peek(src_root)}
    for pid in ids:
        if pid not in known:
            continue
        new, n = pid, 2
        while os.path.exists(os.path.join(mine, new)):
            new, n = f"{pid}{n}", n + 1
        tmp = os.path.join(mine, f".{new}.copying")          # shows up in the list only when it is whole
        shutil.rmtree(tmp, ignore_errors=True)
        log(f"copying {pid} ...")
        try:
            shutil.copytree(os.path.join(src_root, pid), tmp, ignore=shutil.ignore_patterns(".lock", "*.tmp"))
            h = header(tmp)
            h["id"] = new
            write_json(os.path.join(tmp, "project.json"), h, indent=1)
            os.replace(tmp, os.path.join(mine, new))
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        done.append(new)
    log(f"{len(done)} project{'s' if len(done) != 1 else ''} brought over")
    return done
