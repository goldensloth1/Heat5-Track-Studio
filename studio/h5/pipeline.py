"""Heat 5 build: project -> H5 Core mod, in steps (all work files under <project>/build/h5; the mod in the finished-tracks folder):

  1 collision   project physics surfaces -> collision.npz (+ y offset)
  2 base        pick the base track (or the user's choice); re-read its bundle if the game changed; it must have enough colliders
  3 gameplay    racing line / pits / S/F -> gameplay.json (Heat 5's load-crash rules checked here)
  4 art         meshes / materials / textures -> vis/
  5 bundle      write the port into a copy of the base's .sab
  6 verify      re-open the written bundle and check it
  7 ui          slot.txt + menu art
  8 mod         the H5 Core mod folder (+ zip) in the finished-tracks folder (modfolder.py)

Nothing in the game folder is written (unless the finished-tracks folder IS the game's Mods folder); the stock
bundles are only read.
"""
import json
import math
import os
import time

import numpy as np

from ..core import fsutil
from . import builder, catalog as CAT, collision, dirt as DIRT, donors as DN, gamedata, modfolder, night as NIGHT, ui, verify, visual

STEPS = ["collision", "base", "gameplay", "art", "bundle", "verify", "ui", "mod"]
LABELS = {"collision": "Collision", "base": "Base track", "gameplay": "Racing data", "art": "Track art", "bundle": "Heat 5 bundle",
          "verify": "Checks", "ui": "Menu art + slot", "mod": "H5 Core mod"}


CHUNK = 60000

# ------------------------------------------------------------------------------------------------ quick rebuilds (2026-12-22)
# Each slow step keeps a fingerprint of what it reads; when it matches the last build and its output is still there, the step is
# reused. A name / picture change rebuilds only the menu art, slot.txt and the zip (seconds); a line taught from the user's laps redoes
# the racing data + bundle, not the collision, art or pictures. A change to the studio's own code for a step redoes that step.
_HERE = os.path.dirname(os.path.abspath(__file__))


def _code(*mods):
    import hashlib
    h = hashlib.sha1()
    for m in mods:
        with open(os.path.join(_HERE, m + ".py"), "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def _fp(*parts):
    import hashlib
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _files(*paths):
    """size + mtime of files (missing = None)"""
    out = []
    for p in paths:
        try:
            s = os.stat(p)
            out.append([os.path.basename(p), s.st_size, int(s.st_mtime)])
        except OSError:
            out.append([os.path.basename(p), None])
    return out


def _hash(path):
    import hashlib
    h = hashlib.sha1()
    try:
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
    except OSError:
        return None
    return h.hexdigest()


def _coarse(pts):
    """a line's rough place (count / 50, box to 25 m): the collision filters near the line, a taught line moves it a few metres"""
    a = np.asarray(pts or [[0, 0, 0]], np.float64).reshape(-1, 3)
    return [len(a) // 50] + np.round(np.r_[a.min(0), a.max(0)] / 25.0).astype(int).tolist()


def fingerprints(pr, out):
    d = pr.d
    se = d.get("settings") or {}
    tex = sorted(os.listdir(os.path.join(pr.folder, "textures"))) if os.path.isdir(os.path.join(pr.folder, "textures")) else []
    info = d.get("info") or {}
    vis = os.path.join(out, "vis")
    return {
        "collision": _fp(_code("collision", "common", "walls", "solid", "seal", "reach", "slots"), d.get("objects"), d.get("meshes"), d.get("surfaces"),
                         se.get("terrain_fill"), se.get("h5_multilevel"), se.get("bridge"), _coarse((d.get("line") or {}).get("points")),
                         _coarse((d.get("pit") or {}).get("lane"))),
        "art": _fp(_code("visual", "common", "trees"), _code("../aclayers"), se.get("trees_3d"), *([True] if NIGHT.wanted(d) else []), _coarse((d.get("line") or {}).get("points")), DIRT.is_dirt(d), d.get("objects"), d.get("meshes"), d.get("materials"), d.get("surfaces"),
                   d.get("source"), tex),
        "bundle": _fp(_code("builder", "common", "dirt"), DIRT.is_dirt(d), _hash(os.path.join(out, "collision.npz")), _hash(os.path.join(out, "gameplay.json")),
                      _files(os.path.join(vis, "meshes.pkl"), os.path.join(vis, "materials.json")),
                      [info.get(k) for k in ("latitude", "longitude", "timezone")], se.get("h5_multilevel"), *([_code("night")] if NIGHT.wanted(d) else [])),
        "pictures": _fp(_code("render"), _files(os.path.join(vis, "meshes.pkl"), os.path.join(vis, "materials.json")),
                        _coarse(_gp_center(out))),
    }


def _gp_center(out):
    try:
        return json.load(open(os.path.join(out, "gameplay.json")))["center"]
    except (OSError, ValueError, KeyError):
        return None


def colliders_needed(col):
    """Fewest MeshColliders the collision needs after builder.py's merges (16-bit chunks of 65000 vertices)."""
    n = lambda k: len(col[k + "_v"])
    road = n("road") + n("berm") + n("apron")
    grass = n("grass") + n("sand") + 4
    return sum(max(1 if v > 4 else 0, math.ceil(v / CHUNK)) for v in (road, grass, n("wall")))


def grass_room(col, colliders):
    """Grass + sand verts (with the catch plane) that fit a base with this many colliders next to the road and walls; 0 = none."""
    n = lambda k: len(col[k + "_v"])
    fixed = sum(max(1 if v > 4 else 0, math.ceil(v / CHUNK)) for v in (n("road") + n("berm") + n("apron"), n("wall")))
    return max(colliders - fixed, 0) * CHUNK


def counts_of(col):
    """vertex counts per collision set (what choose_base needs)"""
    return {k[:-2]: int(len(col[k])) for k in col.files if k.endswith("_v")} if hasattr(col, "files") else dict(col)


def choose_base(d, counts, log=print):
    """The base track a build uses (the Build page and the H-02 check show the same one): the editor's choice, else the best-ranked base
    with enough MeshColliders for this collision; when none has, the best-ranked one keeping >= half the grass detail after the grass
    is simplified (else the one with the most room). Returns (base id, grass verts to simplify to or None, why)."""
    st = d.get("settings") or {}
    col = {k + "_v": range(counts.get(k, 0)) for k in ("road", "berm", "apron", "grass", "sand", "wall")}
    need = colliders_needed(col)
    if st.get("h5_donor_choice"):
        bad = DN.choice_problem(d)
        if bad and bad["stop"]:
            raise DN.BaseChoiceError(bad["text"])
        # a choice that is no base at all falls back to the best fit, as it always did; the reason is no longer "your choice"
        did = DN.resolve(d)
        if not bad and DN.project_facts(d)["kind"] == "superspeedway" and DN.get(did)["kind"] != "superspeedway":
            log(f"  WARNING: this is a superspeedway, and {DN.get(did)['display']} (your choice) has no pack racing: the restrictor engine, "
                "draft partners and superspeedway AI come only with Daytona or Talladega as the base track")
        return did, None, f"best fit: {bad['text']}" if bad else "your choice"
    picked = DN.pick(d)
    ranked = picked["ranked"]
    if (picked.get("facts") or {}).get("kind") == "superspeedway":
        # pack racing (the restrictor engine and body, draft partners, the superspeedway AI and draft setting) comes with the base, and
        # only Daytona and Talladega have it. They have 5 and 4 colliders, so a detailed track used to land on Pocono or Gateway and
        # raced without it: here the grass is simplified as far as needed first.
        pack = [r for r in ranked if r["kind"] == "superspeedway"]
        for r in pack:
            if DN.get(r["id"])["noncvx_colliders"] >= need:
                return r["id"], None, ", ".join(r["why"]) or "closest fit"
        room, r = max(((grass_room(col, DN.get(r["id"])["noncvx_colliders"]), r) for r in pack), key=lambda x: x[0], default=(0, None))
        if room > 0:
            return r["id"], room, ", ".join(r["why"]) + "; grass collision simplified to fit, so it keeps its pack racing"
        log("  WARNING: this superspeedway's road and walls don't fit Heat 5's Daytona or Talladega, the only base tracks with pack "
            "racing: it will race like a normal oval. Hide or simplify collision meshes (Surfaces step) to get the draft back")
    for r in ranked:
        f = DN.get(r["id"])
        if f["noncvx_colliders"] >= need:
            return r["id"], None, ", ".join(r["why"]) or "closest fit"
        log(f"  {f['display']}: only {f['noncvx_colliders']} colliders, this track's collision needs {need}")
    fits = [(r, grass_room(col, DN.get(r["id"])["noncvx_colliders"])) for r in ranked]
    have = counts.get("grass", 0) + counts.get("sand", 0) + 4
    fits = [(r, room) for r, room in fits if room > 0]
    if not fits:
        fixed = need - max(1 if have > 4 else 0, math.ceil(have / CHUNK))
        most = max((DN.get(r["id"])["noncvx_colliders"] for r in ranked), default=0)
        raise RuntimeError(f"this track's road and walls alone need {fixed} colliders (their collision has "
                           f"{sum(counts.get(k, 0) for k in ('road', 'berm', 'apron', 'wall'))} vertices), and the roomiest base track of "
                           f"this kind has {most}: hide or simplify collision meshes (Surfaces step)")
    good = [(r, room) for r, room in fits if room >= have * 0.5]
    r, room = good[0] if good else max(fits, key=lambda x: x[1])
    return r["id"], room, (", ".join(r["why"]) or "closest fit") + "; grass collision simplified to fit"


def run(pr, steps=None, log=print, cancel=None, out_dir=None, project_id=None, full=False):
    out = os.path.join(pr.folder, "build", "h5")
    os.makedirs(out, exist_ok=True)
    state_p = os.path.join(out, "build.json")
    try:
        state = json.load(open(state_p, encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    todo = [s for s in STEPS if not steps or s in steps]
    st = pr.d.get("settings") or {}
    version = st.get("version") or "0.1.0"
    multilevel = bool(st.get("h5_multilevel"))
    t_all = time.time()
    res = {}
    fps = state.setdefault("fp", {})
    force = bool(full)                                           # "Full rebuild" redoes every step; otherwise unchanged ones are reused
    reused = []

    def same(key, have):
        return not force and fps.get(key) and fps.get(key) == fingerprints(pr, out)[key] and all(os.path.exists(x) for x in have)
    for i, s in enumerate(todo):
        if cancel is not None and cancel.is_set():
            raise RuntimeError("stopped by the user")
        t0 = time.time()
        log(f"== {LABELS[s]} ({i + 1}/{len(todo)})")
        if s == "collision":
            if same("collision", [os.path.join(out, "collision.npz"), os.path.join(out, "collision_full.npz")]):
                # reused: the base step may have simplified the grass, so start from the full collision again
                import shutil
                shutil.copyfile(os.path.join(out, "collision_full.npz"), os.path.join(out, "collision.npz"))
                log("  unchanged since the last build: reused")
                reused.append(s)
                res[s] = state.get("collision_res") or {}
            else:
                res[s] = collision.build(pr, out, log=log)
                import shutil
                shutil.copyfile(os.path.join(out, "collision.npz"), os.path.join(out, "collision_full.npz"))
                state["collision_res"] = res[s]
            fps["collision"] = fingerprints(pr, out)["collision"]
            state["col_counts"] = counts_of(np.load(os.path.join(out, "collision.npz")))
            state["col_key"] = (pr.d.get("settings") or {}).get("_col_key")
        elif s == "base":
            col = np.load(os.path.join(out, "collision.npz"))
            did, room, why = choose_base(pr.d, counts_of(col), log=log)
            if room is not None:
                # no base has enough: the grass collision is simplified to fit (2026-12-22, fresh Sebring: 14 needed, Mid-Ohio has 13)
                collision.shrink_grass(out, room, log=log, ways=collision.ways_of(pr, out))
            log(f"  base track: {DN.get(did)['display']} ({why})")
            DN.ensure(did, log=log)
            state["base"] = did
            res[s] = dict(base=did)
        else:
            did = state.get("base")
            if not did:
                raise RuntimeError("run the base step first")
            if s == "gameplay":
                try:
                    got = gamedata.build(pr, did, out, log=log)
                except gamedata.DataError as e:
                    pit = pr.d.get("pit") or {}
                    if not pit.get("lane_own"):
                        raise
                    # the way round the walls (pitway) doesn't pass Heat 5's own checks: the track's own lane, the walls across it opened
                    log(f"  pit lane: the way round the walls does not work in Heat 5 ({str(e)[:160]}): once more with the track's own lane")
                    pit["lane"] = pit.pop("lane_own")
                    pr.save()
                    res["collision"] = state["collision_res"] = collision.build(pr, out, log=log)
                    import shutil
                    shutil.copyfile(os.path.join(out, "collision.npz"), os.path.join(out, "collision_full.npz"))
                    fps["collision"] = fingerprints(pr, out)["collision"]
                    state["col_counts"] = counts_of(np.load(os.path.join(out, "collision.npz")))
                    _, room, _ = choose_base(pr.d, state["col_counts"], log=lambda *a: None)
                    if room is not None:
                        collision.shrink_grass(out, room, log=log, ways=collision.ways_of(pr, out))
                    got = gamedata.build(pr, did, out, log=log)
                res[s] = {k: v for k, v in got["checks"].items()}
            elif s == "art":
                if same("art", [os.path.join(out, "vis", "meshes.pkl"), os.path.join(out, "vis", "materials.json")]) and \
                        fps.get("art_vis") == _files(os.path.join(out, "vis", "meshes.pkl")):
                    log("  unchanged since the last build: reused")
                    reused.append(s)
                    res[s] = state.get("art_res") or {}
                else:
                    res[s] = visual.build(pr, out, log=log)
                    state["art_res"] = {k: v for k, v in res[s].items() if isinstance(v, (int, float, str))} if isinstance(res[s], dict) else {}
                fps["art"] = fingerprints(pr, out)["art"]
                fps["art_vis"] = _files(os.path.join(out, "vis", "meshes.pkl"))
            elif s == "bundle":
                tid, bundle = ui.track_id(pr)
                if same("bundle", [state.get("sab") or os.path.join(out, "-"), ]) and fps.get("bundle_base") == did and \
                        state.get("sab", "").endswith(bundle) and fps.get("sab") == _files(state["sab"]):
                    log("  unchanged since the last build: reused")
                    reused.append(s)
                    res[s] = dict(path=state["sab"])
                else:
                    res[s] = builder.build(pr, did, out, bundle, log=log, multilevel=multilevel)
                    state["sab"] = res[s]["path"]
                    state.pop("verified_sab", None)
                fps["bundle"] = fingerprints(pr, out)["bundle"]
                fps["bundle_base"] = did
                fps["sab"] = _files(state["sab"])
            elif s == "verify" and state.get("verified_sab") == fps.get("sab") and not state.get("verify") and not force:
                log("  the bundle is the one already checked: reused")
                reused.append(s)
                res[s] = dict(problems=[])
            elif s == "verify":
                v = verify.verify(state["sab"], os.path.join(out, "collision.npz"), multilevel=multilevel, log=log)
                state["verify"] = v["problems"]
                state["verified_sab"] = fps.get("sab")
                res[s] = dict(problems=v["problems"], verts=v["verts"], colliders=len(v["colliders"]))
                if v["problems"]:
                    raise RuntimeError("the written bundle has problems: " + "; ".join(v["problems"][:6]))
            elif s == "ui":
                gp = json.load(open(os.path.join(out, "gameplay.json")))
                u = ui.build(pr, did, gp, out, version, log=log)
                # the ui folder is named after the bundle: <bundle base>_ui
                dst = os.path.join(out, u["bundle"][:-4] + "_ui")
                if os.path.isdir(dst):
                    import shutil
                    shutil.rmtree(dst)
                fsutil.replace(u["ui"], dst)
                state["ui"] = dst
                from . import render
                import shutil
                pc = os.path.join(out, "pictures_cache")
                cached = [os.path.join(pc, f) for f in ("loading.png", "track_image.png")]
                if same("pictures", cached):
                    for f in cached:
                        shutil.copyfile(f, os.path.join(dst, os.path.basename(f)))
                    log("  track pictures: the built track didn't change, reused")
                    reused.append("pictures")
                else:
                    render.build(out, dst, log=log)      # loading.png + track_image.png from the built art
                    os.makedirs(pc, exist_ok=True)
                    for f in ("loading.png", "track_image.png"):
                        shutil.copyfile(os.path.join(dst, f), os.path.join(pc, f))
                fps["pictures"] = fingerprints(pr, out)["pictures"]
                ui.own_art(pr, dst, log=log)             # the user's own logos / menu picture over the drawn ones
                state["ui_night"] = NIGHT.second(dst, pr.d, u["length_mi"], log=log) if NIGHT.mode(pr.d) == "both" else None
                res[s] = dict(id=u["id"], bundle=u["bundle"])
            elif s == "mod":
                r = modfolder.build(pr, state["sab"], state["ui"], version, DN.get(did)["display"], out_dir, project_id=project_id, log=log,
                                    night_dir=state.get("ui_night"))
                state["mod"], state["zip"] = r["zip"], r["zip"]
                res[s] = r
        state.setdefault("times", {})[s] = round(time.time() - t0, 1)
        json.dump(state, open(state_p, "w", encoding="utf-8"), indent=1)
        log(f"  done in {time.time() - t0:.0f} s")
    log(f"build finished in {time.time() - t_all:.0f} s" + (f" (reused: {', '.join(reused)})" if reused else "")
        + (f": {state.get('mod')}" if "mod" in todo else ""))
    return dict(state, steps=res, reused=reused)
