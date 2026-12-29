"""The corners of a lap, numbered from the start line, and the AI's speed in single ones (AI step: "Corner by corner").

settings.ai_corners = [{"at": [x, y, z], "f": 1.05}, ...]: the corner whose middle is there, its speed times f. Kept by place, not by
number, so the setting stays with its corner when the line or the start line is moved."""
import numpy as np

LOW, HIGH = 0.70, 1.20
STEP = 2.0


def find(track):
    """-> [{"n", "name", "at", "a", "b", "apex", "lap", "radius", "dir"}] in driving order; a / apex / b in m from S/F, points in the editor's frame"""
    from .. import geometry as G
    from scipy.ndimage import gaussian_filter1d
    L = (track.get("line") or {}).get("points") or []
    if len(L) < 20:
        return []
    P = np.asarray(L, np.float64)
    sf = track.get("sf")
    if sf and sf.get("l") and sf.get("r"):
        m = (np.asarray(sf["l"], float) + np.asarray(sf["r"], float)) / 2
        P = np.roll(P, -int(np.argmin(np.linalg.norm((P - m)[:, [0, 2]], axis=1))), 0)
    Q, _, lap = G.resample(P, STEP, True)
    Q = np.asarray(Q)
    n, ds = len(Q), lap / len(Q)
    d = np.roll(Q, -1, 0) - Q
    turn = np.diff(np.unwrap(np.r_[(h := np.arctan2(d[:, 0], d[:, 2])), h[0]]))
    turn = (turn + np.pi) % (2 * np.pi) - np.pi
    k = gaussian_filter1d(turn, 8.0 / ds, mode="wrap") / ds                       # 1/m, + = left with x right, z to the viewer
    oval = (track.get("info") or {}).get("kind") not in ("road", "street", None)
    on = np.abs(k) > (1 / 600.0 if oval else 1 / 350.0)
    if on.all() or not on.any():
        return []
    start = int(np.argmin(on))                                                    # begin the count on a straight, so no corner is cut in two
    idx = np.r_[start:n, 0:start]
    runs, cur = [], []
    for i in idx:
        if on[i] and cur and np.sign(k[i]) != np.sign(k[cur[-1]]):
            runs.append(cur)
            cur = []
        if on[i]:
            cur.append(i)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    merged = []                                                                   # one corner that opens up for a moment in the middle
    for r in runs:
        if merged and np.sign(k[r[0]]) == np.sign(k[merged[-1][-1]]) and ((r[0] - merged[-1][-1]) % n) * ds < (15.0 if not oval else 60.0):
            j = merged[-1][-1]
            merged[-1] += [(j + q) % n for q in range(1, (r[0] - j) % n)] + r
        else:
            merged.append(list(r))
    out = []
    for r in merged:
        deg = abs(np.degrees(turn[r].sum()))
        if deg < 15.0:
            continue
        parts = [r]
        if not oval:                                                              # two corners the same way with an open piece between them
            parts, w, last = [], np.abs(k[r]), 0
            for j in range(4, len(r) - 4):
                m0, m1 = w[last:j].max(), w[j + 1:].max()
                if w[j] == w[max(j - 6, 0):j + 7].min() and w[j] < 0.4 * min(m0, m1) and min(
                        abs(np.degrees(turn[r[last:j]].sum())), abs(np.degrees(turn[r[j:]].sum()))) > 25:
                    parts.append(r[last:j])
                    last = j
            parts.append(r[last:])
        if oval and deg > 120.0:                                                  # both ends of an oval are two turns each
            c, m = np.cumsum(np.abs(turn[r])), max(int(round(deg / 90.0)), 2)
            cuts = [int(np.searchsorted(c, c[-1] * q / m)) for q in range(1, m)]
            parts = [x.tolist() for x in np.split(np.array(r), cuts) if len(x) > 3]
        for p in parts:
            w = np.abs(k[p])
            x = p[len(p) // 2] if oval else p[int(np.argmax(w))]
            out.append(dict(at=np.round(Q[x], 2).tolist(), a=p[0] * ds, b=p[-1] * ds, apex=x * ds, lap=lap,
                            radius=round(float(1 / max(w.max(), 1e-6))), deg=round(float(np.degrees(np.abs(turn[p]).sum()))),
                            dir="left" if k[x] > 0 else "right"))
    out.sort(key=lambda c: c["apex"])
    for i, c in enumerate(out):
        c["n"], c["name"] = i + 1, f"Turn {i + 1}"
    return out


def factors(track, wanted):
    """settings.ai_corners -> [(corner, factor)] of the corners that are changed"""
    out = []
    cs = find(track) if wanted else []
    for w in wanted or []:
        try:
            at, f = np.asarray(w["at"], float), min(max(float(w["f"]), LOW), HIGH)
        except (KeyError, TypeError, ValueError):
            continue
        if not cs or not np.isfinite(at).all() or len(at) != 3 or abs(f - 1) < 1e-3:
            continue
        d = [np.linalg.norm((np.asarray(c["at"]) - at)[[0, 2]]) for c in cs]
        i = int(np.argmin(d))
        if d[i] < 80.0:
            out.append((cs[i], f))
    return out


def apply(v, seg, changes, slow):
    """v = speeds (m/s) at points `seg` m apart from S/F on; slow = gamedata.slow_spots (brakes for a slower corner before it)"""
    v = np.array(v, np.float64)
    s = np.r_[0.0, np.cumsum(seg)][:-1]
    lap = float(np.sum(seg))
    g = np.ones(len(v))
    for c, f in changes:
        if f <= 1:
            continue
        a, b = c["a"] / c["lap"] * lap, c["b"] / c["lap"] * lap
        mid, half = (a + ((b - a) % lap) / 2) % lap, ((b - a) % lap) / 2
        off = np.abs((s - mid + lap / 2) % lap - lap / 2) - half                  # m outside the corner; the gain fades out over 40 m
        g = np.maximum(g, 1 + (f - 1) * 0.5 * (1 + np.cos(np.pi * np.clip(off / 40.0, 0, 1))))
    v = np.where(g > 1, np.maximum(v, np.minimum(v * g, max(float(v.max()), 1.0))), v)
    low = [(c["a"] / c["lap"] * lap, c["b"] / c["lap"] * lap, f) for c, f in changes if f < 1]
    return slow(v, seg, low) if low else v


def info(track, settings):
    """For the AI step: the corners, each with about how fast the Cup AI takes it (mph) before the sliders"""
    cs = find(track)
    if not cs:
        return []
    from . import pace
    from .aitune import settings as tune
    from .. import geometry as G
    from .dirt import is_dirt
    P = np.asarray(track["line"]["points"], np.float64)
    Q, _, _ = G.resample(P, 1.0, True)
    Q = np.asarray(Q)
    oval = (track.get("info") or {}).get("kind") not in ("road", "street", None)
    try:
        v = None if is_dirt({"info": track.get("info") or {}, "settings": settings}) else (pace.oval_lap if oval else pace.road_lap)(Q)
    except Exception:
        v = None
    taught = np.asarray((track.get("line") or {}).get("speed") or [], float)
    if settings.get("taught_laps") and len(taught) == len(P):
        Q, v = P, taught
    if v is not None and oval and not settings.get("taught_laps"):
        v = None                                                                  # the banking counts there and is measured by the build
    x = tune({"settings": settings})["speed"]
    for c in cs:
        if v is not None:
            i = int(np.argmin(np.linalg.norm((Q - c["at"])[:, [0, 2]], axis=1)))
            c["mph"] = round(float(v[max(i - 8, 0):i + 9].min()) * x * 2.237)
    return cs
