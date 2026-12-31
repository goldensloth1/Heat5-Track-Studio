"""Test drive & teach the AI (home page): the player's practice laps -> the AI line and speeds.

The studio never puts anything in the game itself: every piece is a zip the player adds in the Heat 5 Mod Manager.
1. logger_zip(): "Download lap logger" writes <finished tracks>\\Track Studio Lap Logger.zip, an H5 Core mod holding
   H5TrackLoader\\plugins\\H5TrackStudio.LapRecorder.dll (tools/laprecorder). The track itself is the build's zip.
2. The player drives practice laps. The logger writes one file per lap to <game>\\TrackStudioLaps\\<track id>\\ (Heat 5 frame,
   20 samples a second), on studio tracks only.
3. laps(pr) lists them with what makes a lap usable (full lap, no stop, not through the pits); teach(pr, files) turns the chosen laps
   into the racing line (best lap's shape, the other laps averaged in), its speeds and the Cup lap target, as ONE undoable step.
"""
import glob
import json
import os
import re
import subprocess
import time

import numpy as np

from ..core import fsutil
from .. import paths
from ..core.project import ProjectError
from . import dirt as DIRT
from .common import left_of, tangents, to_h5

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORDER = os.path.join(HERE, "data", "plugin", "H5TrackStudio.LapRecorder.dll")
RECORDER_MOD = "Track Studio Lap Logger"


class TestDriveError(ProjectError):
    pass


def game_running():
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq NASCARHeat5.exe"], capture_output=True, text=True,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        return "NASCARHeat5.exe" in out
    except OSError:
        return False


def h5core(game):
    """H5 Core installed in this game? (its Mods folder + H5TL.Plugins, which puts add-on tracks in the careers)"""
    return bool(game) and os.path.isdir(os.path.join(game, "Mods")) and \
        os.path.isfile(os.path.join(game, "H5TrackLoader", "H5TL.Plugins.dll"))


def laps_dir(game, tid):
    return os.path.join(game, "TrackStudioLaps", tid) if game and tid else ""


def logger_in_game(game):
    """Is the lap logger in the game? H5 Core copies a mod's H5TrackLoader\\plugins into the game at start; before that it sits in Mods."""
    if not game:
        return False
    dll = os.path.join("H5TrackLoader", "plugins", "H5TrackStudio.LapRecorder.dll")
    if os.path.isfile(os.path.join(game, dll)):
        return True
    mods = os.path.join(game, "Mods")
    try:
        return any(os.path.isfile(os.path.join(mods, n, dll)) for n in os.listdir(mods) if not n.startswith("_"))
    except OSError:
        return False


def status(pr):
    from .. import h5build
    game = paths.get("h5_game_dir")
    tid = h5build.track_id(pr)
    built = h5build.built_mods(pr)
    n = len(glob.glob(os.path.join(laps_dir(game, tid), "*.csv"))) if tid else 0
    return dict(game=game, h5core=h5core(game), running=game_running(), track_id=tid, built=bool(built),
                zip=built[0]["zip"] if built else None, logger=logger_in_game(game), laps=n, laps_dir=laps_dir(game, tid))


LOGGER_README = """Track Studio Lap Logger (H5 Core mod, made by Heat 5 Track Studio)
==================================================================
Records your laps on tracks made with Heat 5 Track Studio (nothing on other tracks), one file per lap, into
<NASCAR Heat 5>\\TrackStudioLaps\\<track id>\\. Heat 5 Track Studio reads them ("My laps & teach the AI") to build the AI line.

INSTALL      needs H5 Core. Heat 5 Mod Manager: Mods Folder... > Add zip (this zip), then start the game.
SWITCH OFF   untick it in the Mod Manager's Mods Folder window.
"""


def logger_zip(out_dir=None, log=print):
    """-> path of Track Studio Lap Logger.zip (H5 Core mod, one top folder like every studio zip) in the finished-tracks folder."""
    out_dir = out_dir or paths.output_dir()
    if not out_dir:
        raise TestDriveError("pick a folder for finished tracks first")
    if not os.path.isfile(RECORDER):
        raise TestDriveError(f"the lap logger is missing ({RECORDER}): run tools/laprecorder/build.sh")
    os.makedirs(out_dir, exist_ok=True)
    zp = os.path.join(out_dir, RECORDER_MOD + ".zip")
    tmp = zp + ".tmp"
    import zipfile
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(RECORDER, f"{RECORDER_MOD}/H5TrackLoader/plugins/H5TrackStudio.LapRecorder.dll")    # keeps its fixed mtime
        z.writestr(f"{RECORDER_MOD}/README.txt", LOGGER_README.replace("\n", "\r\n"))
    fsutil.replace(tmp, zp)
    log(f"lap logger: {zp}")
    return zp


# ------------------------------------------------------------------------------------------------ laps
def read_lap(path):
    head = {}
    with open(path, encoding="utf-8") as f:
        first = f.readline()
        for m in re.finditer(r"(\w+)=([^,]+)", first):
            head[m.group(1)] = m.group(2).strip()
        rows = np.loadtxt(f, delimiter=",", skiprows=1, ndmin=2)
    if rows.shape[1] < 7 or len(rows) < 20:
        raise ValueError("too few samples")
    return head, rows


def _y_off(pr):
    for p in (pr.p("build", "flat", "build", "h5", "collision.json"),):
        if os.path.exists(p):
            return float(json.load(open(p))["y_off"])
    return 0.0


def _line_h5(pr):
    L = pr.track.get("line") or {}
    return to_h5(np.asarray(L.get("points") or [[0, 0, 0]], np.float64), _y_off(pr))


def _seg_len(P, closed=False):
    d = np.linalg.norm(np.diff(np.vstack([P, P[:1]]) if closed else P, axis=0), axis=1)
    return float(d.sum())


def laps(pr):
    """-> [{file, lap, time, mode, length, ok, why}] newest first."""
    from .. import h5build
    from scipy.spatial import cKDTree
    game = paths.get("h5_game_dir")
    tid = h5build.track_id(pr)
    folder = laps_dir(game, tid)
    if not folder or not os.path.isdir(folder):
        return []
    line = _line_h5(pr)
    lap_m = _seg_len(line, True) if len(line) > 3 else 0
    lt = cKDTree(line[:, [0, 2]]) if len(line) > 3 else None
    pit = (pr.track.get("pit") or {}).get("lane") or []
    pt = cKDTree(to_h5(np.asarray(pit, np.float64), _y_off(pr))[:, [0, 2]]) if len(pit) > 3 else None
    out = []
    for f in sorted(glob.glob(os.path.join(folder, "*.csv")), key=os.path.getmtime, reverse=True):
        r = dict(file=os.path.basename(f), when=time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(f))))
        try:
            head, rows = read_lap(f)
        except Exception as e:
            out.append(dict(r, ok=False, why=f"unreadable ({e})", time=None))
            continue
        P = rows[:, 1:4]
        length = _seg_len(P)
        gap = float(np.linalg.norm(P[0] - P[-1]))
        t = float(head.get("measured") or rows[-1, 0] - rows[0, 0])
        why = []
        if head.get("mode") and head["mode"] not in ("RM_PRACTICE", "RM_QUALIFY", "RM_RACE"):
            why.append(f"not a driving session ({head['mode']})")
        if lap_m and abs(length - lap_m) > 0.08 * lap_m:
            why.append(f"not a full lap ({length:.0f} m of {lap_m:.0f} m: out lap / cut / reset)")
        if gap > 40:
            why.append("does not close (started in the pits or reset)")
        if float(head.get("min_speed") or 99) < 4.0:
            why.append("stopped on the lap")
        if lt is not None:
            d, _ = lt.query(P[:, [0, 2]])
            if pt is not None:
                dp, _ = pt.query(P[:, [0, 2]])
                if ((dp < 6) & (d > 12)).mean() > 0.02:
                    why.append("went through the pit lane")
            if d.max() > 60:
                why.append(f"left the track ({d.max():.0f} m off the racing line)")
        out.append(dict(r, lap=head.get("lap"), time=round(t, 3), mode=head.get("mode", "").replace("RM_", "").title(),
                        length=round(length), ok=not why, why="; ".join(why)))
    best = min((x["time"] for x in out if x["ok"]), default=None)
    for x in out:
        x["best"] = best is not None and x["ok"] and x["time"] == best
    return out


def _resample(P, step, closed=True):
    Q = np.vstack([P, P[:1]]) if closed else P
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    n = max(int(s[-1] / step), 10)
    u = np.linspace(0, s[-1], n, endpoint=not closed)
    return np.stack([np.interp(u, s, Q[:, k]) for k in range(Q.shape[1])], 1)


def teach(pr, files, log=print):
    """Chosen lap files -> one undoable project step: line points / speeds / edges from the laps, Cup lap target = the best lap."""
    from .. import h5build
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial import cKDTree
    game = paths.get("h5_game_dir")
    tid = h5build.track_id(pr)
    folder = laps_dir(game, tid)
    known = {x["file"]: x for x in laps(pr)}
    use = [known[f] for f in files if f in known]
    if not use:
        raise TestDriveError("no laps chosen")
    bad = [u["file"] for u in use if not u["ok"]]
    if bad:
        raise TestDriveError("these laps can't be used: " + ", ".join(bad))
    use.sort(key=lambda u: u["time"])
    best = use[0]
    y_off = _y_off(pr)
    # each lap as [x, y, z, speed] in Heat 5's frame
    tracks = []
    for u in use:
        _, rows = read_lap(os.path.join(folder, u["file"]))
        tracks.append(np.c_[rows[:, 1:4], np.linalg.norm(rows[:, 4:7], axis=1)])
    B = _resample(tracks[0], 1.0)
    acc = B.copy()
    for T in tracks[1:]:
        D = _resample(T, 0.5)
        _, j = cKDTree(D[:, [0, 2]]).query(B[:, [0, 2]])
        acc += D[j]
    M = acc / len(tracks)
    M[:, [0, 2]] = gaussian_filter1d(M[:, [0, 2]], 3.0, axis=0, mode="wrap")
    M[:, 3] = gaussian_filter1d(M[:, 3], 2.0, mode="wrap")
    old = pr.track.get("line") or {}
    oldP = to_h5(np.asarray(old.get("points") or [], np.float64).reshape(-1, 3), y_off)
    step = float(np.median(np.linalg.norm(np.diff(oldP, axis=0), axis=1))) if len(oldP) > 10 else 3.0
    N = _resample(M, step)
    if len(oldP) > 10:
        # same start and direction as the line it replaces
        T_old = tangents(oldP)
        k0 = int(cKDTree(N[:, [0, 2]]).query(oldP[0, [0, 2]])[1])
        N = np.roll(N, -k0, axis=0)
        if np.dot(tangents(N[:, :3])[0], T_old[0]) < 0:
            N = np.r_[N[:1], N[1:][::-1]]
        # edges: the old edge points stay where they are; the distances follow the new line
        _, j = cKDTree(oldP[:, [0, 2]]).query(N[:, [0, 2]])
        Lv_old = left_of(T_old)
        o = np.einsum("ij,ij->i", N[:, :3] - oldP[j], Lv_old[j])
        left = np.maximum(np.asarray(old["left"], np.float64)[j] - o, 1.0)
        right = np.maximum(np.asarray(old["right"], np.float64)[j] + o, 1.0)
    else:
        left = right = np.full(len(N), 6.0)
    pts = N[:, :3].copy()
    pts[:, 1] -= y_off
    pts[:, 2] *= -1                                  # Heat 5 frame -> the editor's
    new = dict(old)
    new["points"] = np.round(pts, 3).tolist()
    new["speed"] = np.round(N[:, 3], 3).tolist()
    new["left"] = np.round(left, 2).tolist()
    new["right"] = np.round(right, 2).tolist()
    for k in ("left_source", "right_source", "source_speed"):
        if k in new and len(new[k]) != len(pts):
            _, jj = cKDTree(oldP[:, [0, 2]]).query(N[:, [0, 2]])
            new[k] = [old[k][i] for i in jj]
    taught = dict(laps=[u["file"] for u in use], best=best["time"], at=time.strftime("%Y-%m-%d %H:%M"),
                  surface="dirt" if DIRT.is_dirt({"info": pr.track.get("info") or {}, "settings": pr.settings}) else "asphalt")
    ch = [{"doc": "track", "path": ["line"], "new": new},
          {"doc": "settings", "path": ["cup_lap_target"], "new": round(best["time"], 2)},
          {"doc": "settings", "path": ["taught_laps"], "new": taught}]
    op = pr.apply(f"Teach the AI your laps ({len(use)} lap{'s' if len(use) > 1 else ''}, best {best['time']:.2f} s)", ch)
    log(f"racing line from {len(use)} lap(s): {len(pts)} points, best {best['time']:.2f} s -> Cup lap target")
    return dict(points=len(pts), best=best["time"], laps=len(use), op=op.get("seq") if isinstance(op, dict) else None)
