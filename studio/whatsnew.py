"""The "What's new" screen: the notes in whats_new.md, all versions, shown once after the studio updated itself.

whats_new.md is the studio's own copy of the notes, without how things were tested; CHANGELOG.md (GitHub) has the full text. A new version
goes into both.

<APPDATA>/H5TrackStudio2/whats_new.json keeps the newest version whose notes this user has seen. A new user sees nothing: there is no
"new" for them, only the version number they can click for all the notes."""
import json
import os
import re

from . import __version__, paths

SEEN = "whats_new.json"
HEAD = re.compile(r"^## +v?(\d+(?:\.\d+)+)\s*$")


def _ver(v):
    m = re.match(r"v?(\d+(?:\.\d+)*)", str(v or "").strip())
    return tuple(int(x) for x in m.group(1).split(".")) if m else None


def _file():
    p = os.path.join(paths.STUDIO_ROOT, "studio", "whats_new.md")
    return p if os.path.isfile(p) else None


def parse(text):
    """[{version, intro, items}], as written: newest first. items = the "- " points, their lines joined; a line of
    text after the intro (the heading of a group) is an item that starts with "# "."""
    out, cur, open_, para = [], None, False, False
    for line in text.lstrip("\ufeff").splitlines():
        m = HEAD.match(line)
        if m:
            cur, open_, para = {"version": m.group(1), "intro": "", "items": []}, False, False
            out.append(cur)
            continue
        t = line.strip()
        if cur is None or not t:
            open_ = para = False
        elif line.startswith("- "):
            cur["items"].append(t[2:].strip())
            open_ = True
        elif open_:
            cur["items"][-1] += " " + t
        elif not cur["items"] and (para or not cur["intro"]):
            cur["intro"] = (cur["intro"] + " " + t).strip()
            para = True
        else:
            cur["items"].append("# " + t)
            open_ = True
    return out


def notes():
    """The sections up to this version (a section being written for the next one stays out)."""
    p, now = _file(), _ver(__version__)
    if not p:
        return []
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            got = parse(f.read())
    except OSError:
        return []
    return [s for s in got if now is None or _ver(s["version"]) <= now]


def _seen():
    try:
        with open(os.path.join(paths.APP_DIR, SEEN), encoding="utf-8") as f:
            d = json.load(f)
        return _ver(d.get("seen")) if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def mark():
    os.makedirs(paths.APP_DIR, exist_ok=True)
    with open(os.path.join(paths.APP_DIR, SEEN), "w", encoding="utf-8") as f:
        json.dump({"seen": __version__}, f)


def view(used_before):
    """show = the versions to open the screen with: all of them after an update, also those this user never had (empty: don't open it). used_before: this PC has projects or saved settings."""
    n, seen, now = notes(), _seen(), _ver(__version__)
    if now is None:
        updated = False
    elif seen is None:                       # before this screen existed nobody kept count
        updated = used_before
    else:
        updated = now > seen
    show = [s["version"] for s in n] if updated else []
    return {"version": __version__, "notes": n, "show": show, "first": seen is None}
