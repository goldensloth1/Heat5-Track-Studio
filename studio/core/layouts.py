"""Layouts: another version of the same circuit (a short course, a different pit lane, a night variant) as its own project
and its own mod, starting from this project as it is now.

The scenery is shared on disk: store files are hard-linked (no extra space on the same drive; copied when linking isn't
possible). The new project keeps the original import as its source layer, so Compare still shows the imported track;
its history starts empty. Its mod id is new, so both layouts can be installed side by side."""
import json
import os
import shutil
import time

from .project import Project, read_json, write_json


class LayoutError(ValueError):
    pass


def _link_tree(src, dst):
    linked = copied = 0
    for root, _, files in os.walk(src):
        rel = os.path.relpath(root, src)
        os.makedirs(os.path.join(dst, rel), exist_ok=True)
        for f in files:
            a, b = os.path.join(root, f), os.path.join(dst, rel, f)
            if os.path.exists(b):
                continue
            try:
                os.link(a, b)
                linked += 1
            except OSError:
                shutil.copy2(a, b)
                copied += 1
    return linked, copied


def make_layout(pr: Project, dest, new_id, name, layout_name=None):
    pr.flush()
    if os.path.exists(os.path.join(dest, "project.json")):
        raise LayoutError(f"project {new_id} already exists")
    os.makedirs(dest, exist_ok=True)
    linked, copied = _link_tree(pr.p("store"), os.path.join(dest, "store"))
    for f in ("scene.json", "track.json", "import.json"):
        s = pr.p("source", f)
        if os.path.exists(s):
            os.makedirs(os.path.join(dest, "source"), exist_ok=True)
            shutil.copyfile(s, os.path.join(dest, "source", f))
    for doc in ("scene", "track", "settings"):
        d = json.loads(json.dumps(pr.docs[doc]))
        d["_seq"] = 0
        if doc == "settings":
            d.pop("version", None)                  # a new mod starts at its own first version
        write_json(os.path.join(dest, doc + ".json"), d)
    src = dict(pr.header.get("source") or {})
    if layout_name:
        src["layout_name"] = layout_name
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    write_json(os.path.join(dest, "project.json"),
               {"schema": pr.header["schema"], "id": new_id, "name": name, "created": now, "modified": now, "source": src,
                "layout_of": pr.header["id"]}, indent=1)
    open(os.path.join(dest, "history.jsonl"), "wb").close()
    thumb = pr.p("cache", "thumb.png")
    if os.path.exists(thumb):
        os.makedirs(os.path.join(dest, "cache"), exist_ok=True)
        shutil.copyfile(thumb, os.path.join(dest, "cache", "thumb.png"))
    Project.open(dest, readonly=True).close()       # proves it opens
    return {"id": new_id, "name": name, "linked": linked, "copied": copied}


def layouts_of(projects_root, pid):
    """Projects made as layouts of pid, and the one pid was made from."""
    out = []
    for n in sorted(os.listdir(projects_root)) if os.path.isdir(projects_root) else []:
        try:
            h = read_json(os.path.join(projects_root, n, "project.json"))
        except (OSError, ValueError):                        # a damaged project: not a layout of this one
            continue
        if isinstance(h, dict) and (h.get("layout_of") == pid or n == pid):
            out.append({"id": n, "name": h.get("name"), "layout_of": h.get("layout_of")})
    return out
