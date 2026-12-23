"""Build a project into an H5 Core track mod: pre-build checks -> flatten (studio/flatten.py: the v2 project as the v1-shaped
project the Heat 5 pipeline reads) -> studio/h5/pipeline.py (collision, base track, racing data, art, bundle, checks, menu art,
mod folder + zip in the finished-tracks folder).

The flat copy lives in <project>/build/flat; the Heat 5 work files in <project>/build/flat/build/h5 (art and the base track
extract are reused by the next build). The in-game track id is pinned in <project>/build/track_id.txt at the first build, so
renaming the track later never makes a second track in the game.
"""
import os
import shutil

from . import paths
from .core import validate as V
from .flatten import flatten

STEPS = ["collision", "base", "gameplay", "art", "bundle", "verify", "ui", "mod"]


class Blocked(RuntimeError):
    def __init__(self, findings):
        self.findings = findings
        super().__init__("the build can't start: " + "; ".join(f"{f['rule']} {f['text']}" for f in findings))


def _pin_paths(pr):
    return pr.p("build", "track_id.txt"), os.path.join(pr.p("build", "flat"), "build", "track_id.txt")


def build(pr, steps=None, log=print, cancel=None, check=True, out_dir=None, full=False):
    pr.flush()
    out_dir = out_dir or paths.output_dir()
    if check:
        found = V.run(pr, stage="pre-build")
        for f in found:
            if f["severity"] != "info":
                log(f"check {f['rule']} ({f['severity']}): {f['text']}")
        bad = V.blocking(found)
        if bad:
            raise Blocked(bad)
    flat = flatten(pr, log=log)
    flat.d.setdefault("settings", {})["_col_key"] = collision_key(pr)        # the Build page's base check knows the collision is current
    mine, theirs = _pin_paths(pr)
    if os.path.exists(mine):
        os.makedirs(os.path.dirname(theirs), exist_ok=True)
        shutil.copyfile(mine, theirs)
    from .h5 import pipeline
    try:
        res = pipeline.run(flat, steps=steps, log=log, cancel=cancel, out_dir=out_dir, project_id=pr.header.get("id"), full=full)
    finally:
        if os.path.exists(theirs) and not os.path.exists(mine):
            os.makedirs(os.path.dirname(mine), exist_ok=True)
            shutil.copyfile(theirs, mine)
    out = {"mod": res.get("mod"), "zip": res.get("zip"), "base": res.get("base"), "out_dir": out_dir, "reused": res.get("reused") or []}
    return out


def track_id(pr):
    """The pinned in-game id (None before the first build)."""
    mine, _ = _pin_paths(pr)
    try:
        return open(mine, encoding="utf-8").read().strip() or None
    except OSError:
        return None


def built_mods(pr=None):
    """Studio mods in the finished-tracks folder (one project's, or all)."""
    from .h5 import modfolder as MF
    tid = track_id(pr) if pr is not None else None
    if pr is not None and not tid:
        return []
    return MF.find_built(paths.output_dir(), tid)


# ------------------------------------------------------------------------------------------------ the base track the build will use
def collision_key(pr):
    """What the collision is made from (scene nodes' meshes / placement / surfaces, the surface table, the line's rough place):
    a collision built from the same key has the same size, so the base choice made from it still holds."""
    import hashlib
    import json
    from .h5.pipeline import _coarse
    nodes = (pr.scene or {}).get("nodes") or {}
    keep = ("kind", "parent", "t", "r", "s", "mesh", "collision", "in_game", "hidden", "deleted")
    rows = sorted((k, [n.get(x) for x in keep]) for k, n in nodes.items())
    tr = pr.track or {}
    se = pr.settings or {}
    raw = json.dumps([rows, tr.get("surfaces"), _coarse((tr.get("line") or {}).get("points")), _coarse((tr.get("pit") or {}).get("lane")),
                      se.get("terrain_fill"), se.get("h5_multilevel")], sort_keys=True, default=str)
    return hashlib.sha1(raw.encode()).hexdigest()


def base_for_page(pr, d):
    """(base id, why, known): the base the next build uses. known = False when this collision hasn't been measured yet (the Build page
    then measures it in the background: pipeline's collision step, which the build reuses)."""
    import json
    from .h5 import pipeline, donors as DN
    try:
        st = json.load(open(pr.p("build", "flat", "build", "h5", "build.json"), encoding="utf-8"))
    except (OSError, ValueError):
        st = {}
    if (pr.settings or {}).get("h5_donor_choice"):
        bad = DN.choice_problem(d)               # same wording as pipeline.choose_base (a choice of the other kind: H-02 stops the build)
        return DN.resolve(d), f"best fit: {bad['text']}" if bad else "your choice", True
    if st.get("col_counts") and st.get("col_key") == collision_key(pr):
        did, room, why = pipeline.choose_base(d, st["col_counts"], log=lambda *a: None)
        return did, why, True
    return DN.resolve(d), None, False
