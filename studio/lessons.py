"""What the Road America / Sebring / Spa / Nordschleife (+ Kentucky) ports needed by hand, 2026-12-08..13, as defaults the
build applies by itself and as geometry the checks (core/validate.py, rules P-xx) read.

Every number here comes from those ports' notes (memory: roadamerica-port, sebring-port, spa-port, nordschleife-acc-port,
kentucky-heat5-port, starter-zone-wrap-crash, slot-donor-leftovers, source-art-only). Things the user REVERTED stay out of
the defaults (Spa La Source 2-wide AI cap, starter zone [45, 25], [12, 2], locator_offset as a qualify fix, game trees / game
grass on a port).

Frames: the project's points are AC frame (x, y up, z); "s" = metres along the editor racing line from the S/F line, in the
driving direction (= the built ring's s minus line_start_before_sf, to ~1 m: the build moves the line a little).
"""
import math

import numpy as np

# ------------------------------------------------------------------------------------------------ build defaults
# Road courses (all three AC ports ended on these; trackport's own defaults are Watkins Glen's 2.3 m lane margin, no wall floor,
# one speed ratio for every car group):
#   line_margin 1.2  AI lanes 1.2 m inside the edges (2.3 left the lanes p50 6.0 / min 4.0 m vs COTA 8.9 / 5.4 = stack-ups)
#   line_wall_min 1.6  racing line >= 1.6 m (car centre) from any wall (Spa La Source ran 2.07 m from the pit-exit wall)
#   group_shapes  each car group's own speed shape fitted on the donor (stock road courses), not one ratio
ROAD_DEFAULTS = {"line_margin": 1.2, "line_wall_min": 1.6, "group_shapes": True}
# Every track: the stall-side pit half-width along the stall row (stock COTA 0.97 m, Kansas 0.8; ours 2 m = passing AI drove
# through the stall row: RA, Sebring, Spa, Kentucky all ended on 0.6)
ALL_DEFAULTS = {"pit_stall_w": 0.6}

DEFAULT_ZONE = {"road": (80.0, 30.0), "short": (55.0, 30.0)}       # others (ovals): (220, 160)
ZONE_RING_END_MIN = 25.0      # m: a green spot in the last ~25 m of the ghost ring = FATAL on race load (RVA 0x440e283, RA [12,2])
ZONE_END_MIN = 30.0           # m before S/F: Spa [45, 25] = the game waved the start off twice; 80..30 / 100..75 go green first time
PACK_ROOM_BAD = 200.0         # m between ring index 0 and the zone: the placer squeezes 20 rows in there (Spa +101..121 = 0.6 m gaps)
PACK_ROOM_OK = 300.0
PACK_LEN = 220.0              # m: a 40-car field two-wide (Spa logs: tail ~190 m behind the leader)
PACK_MIN_RADIUS = 90.0        # m: the pack's tail in a tighter corner at the green = Spa Bus Stop wrecks (R ~20-40 m there)
GREEN_TO_CORNER_MIN = 350.0   # m from the green spot to the first hard corner (Spa La Source 266 m = 35-car jam; ~410 m was fine)
HARD_CORNER_R = 45.0          # m: a hairpin / chicane radius (La Source ~25 m, Bus Stop ~20 m, RA T5 ~35 m)

LAT_G_P95_MAX = 1.65          # stock road lines ask 1.37-1.65 g p95 (WG 1.8 max); RA asked 1.57 p95 / 2.27 max, Spa 1.7-2.0
GAME_ART_KEYS = ("game_grass", "game_grass_maps", "game_grass_tint", "stock_trees", "game_trees", "grass3d")
KERB_RE = r"curb|kerb|rumble"


def kind(track):
    return ((track.get("info") or {}).get("kind")) or "road"


def effective(settings, kind_):
    """settings + the defaults the build adds (recipe.py); never overrides what the project sets (None counts as set)."""
    out = dict(ALL_DEFAULTS)
    if kind_ == "road":
        out.update(ROAD_DEFAULTS)
    out.update({k: v for k, v in (settings or {}).items()})
    return out


def zone(settings, kind_):
    z = (settings or {}).get("starter_decision")
    if z:
        return float(z[0]), float(z[1])
    return DEFAULT_ZONE.get(kind_, (220.0, 160.0))


def speeds_rebuilt(settings, kind_):
    """True when the build makes the AI speeds on the FINAL line itself (aiprofile / speeds_from_model / driven laps), so
    the editor speeds can't overdrive the AI."""
    s = settings or {}
    prof = (s.get("ai") or {}).get("profile", "default")
    if prof == "default":
        prof = {} if kind_ == "road" else None
    return bool(s.get("speeds_from_model") or s.get("driven_line") or (prof is not None and prof is not False))


# ------------------------------------------------------------------------------------------------ line geometry
class Line:
    """The editor racing line measured from the S/F line."""

    def __init__(self, track):
        L = track.get("line") or {}
        P = np.asarray(L.get("points") or [], np.float64).reshape(-1, 3)
        self.P, self.n = P, len(P)
        self.ok = self.n >= 10
        if not self.ok:
            return
        self.left = np.asarray(L.get("left") or [6.0] * self.n, np.float64)
        self.right = np.asarray(L.get("right") or [6.0] * self.n, np.float64)
        if len(self.left) != self.n:
            self.left = np.full(self.n, 6.0)
        if len(self.right) != self.n:
            self.right = np.full(self.n, 6.0)
        v = L.get("speed") or []
        self.v = np.asarray(v, np.float64) if len(v) == self.n else None
        xz = P[:, [0, 2]]
        d = np.roll(xz, -1, 0) - xz
        self.seg = np.linalg.norm(d, axis=1)
        self.L = float(self.seg.sum())
        t = np.roll(xz, -1, 0) - np.roll(xz, 1, 0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        self.t = t                                   # xz tangent
        self.lv = np.stack([t[:, 1], -t[:, 0]], 1)   # xz left (AC: x right, z forward -> left = (tz, -tx), the import rule)
        cum = np.r_[0.0, np.cumsum(self.seg)[:-1]]
        sf = track.get("sf")
        self.k_sf = 0
        if sf:
            mid = (np.asarray(sf["l"], float) + np.asarray(sf["r"], float)) / 2
            self.k_sf = int(np.argmin(np.linalg.norm(xz - mid[[0, 2]], axis=1)))
        self.s = (cum - cum[self.k_sf]) % self.L      # metres after the S/F line
        step = float(np.median(self.seg)) or 3.0
        self.R = radius(xz, step)

    def at(self, s):
        """index of the line point at s (m after S/F, any sign)."""
        return int(np.argmin(np.abs((self.s - s % self.L + self.L / 2) % self.L - self.L / 2)))

    def span(self, s0, s1):
        """indices with s in [s0, s1] (wraps)."""
        s0, s1 = s0 % self.L, s1 % self.L
        return np.where((self.s >= s0) & (self.s <= s1))[0] if s0 <= s1 else np.where((self.s >= s0) | (self.s <= s1))[0]

    def nearest(self, q_xz):
        from scipy.spatial import cKDTree
        if not hasattr(self, "_kd"):
            self._kd = cKDTree(self.P[:, [0, 2]])
        return self._kd.query(np.asarray(q_xz, np.float64).reshape(-1, 2))

    def lateral(self, q_xz):
        """-> (index, signed lateral m (+ = left), along m) of points against their nearest line point."""
        d, i = self.nearest(q_xz)
        q = np.asarray(q_xz, np.float64).reshape(-1, 2)
        r = q - self.P[i][:, [0, 2]]
        return i, np.einsum("ij,ij->i", r, self.lv[i]), np.einsum("ij,ij->i", r, self.t[i])


def radius(xz, step, span_m=15.0):
    k = max(2, int(round(span_m / max(step, 0.1))))
    a, b, c = np.roll(xz, k, 0), xz, np.roll(xz, -k, 0)
    ab, bc, ca = np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)
    cross = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    return np.where(cross > 1e-9, ab * bc * ca / np.maximum(2 * cross, 1e-9), 1e9)


# ------------------------------------------------------------------------------------------------ starter zone
def starter_zone(line, settings, kind_):
    """The rolling-start green zone on the ghost ring (silverstone_trackdata: zone = (S/F - back) on a ring whose index 0 is
    line_start_before_sf before the S/F; the placer fits the whole pack between index 0 and the spot it picks)."""
    b0, b1 = zone(settings, kind_)
    lsb = float((settings or {}).get("line_start_before_sf") or 0.0)
    L = line.L
    s_begin, s_end = (lsb - b0) % L, (lsb - b1) % L
    wraps = s_end < s_begin
    return dict(begin=b0, end=b1, lsb=lsb, ring_begin=s_begin, ring_end=s_end, wraps=wraps, room=s_begin,
                to_ring_end=L - max(s_begin, s_end) if not wraps else 0.0, L=L,
                green_s=-b1, begin_s=-b0)          # s after S/F of the zone's ends (negative = before the line)


def fix_zone(line, settings, kind_):
    """A safe zone for this lap: the default 80..30 m before S/F if the pack fits on the ring, else the ring started further
    back (line_start_before_sf) so it does."""
    b0, b1 = DEFAULT_ZONE.get(kind_, (220.0, 160.0))
    lsb = float((settings or {}).get("line_start_before_sf") or 0.0)
    if lsb and (lsb - b0) % line.L < PACK_ROOM_OK:
        lsb = 0.0                       # a ring start that leaves no pack room: back to the ring starting at S/F
    return {"starter_decision": [b0, b1], "line_start_before_sf": lsb or None}


def pack_corner(line, z):
    """Tightest radius under the pack (the PACK_LEN before the zone's start) -> (R, s)."""
    idx = line.span(z["begin_s"] - PACK_LEN, z["begin_s"])
    if not len(idx):
        return None, None
    k = idx[np.argmin(line.R[idx])]
    return float(line.R[k]), float(line.s[k])


def first_hard_corner(line, s_from, limit=1500.0):
    idx = line.span(s_from, s_from + limit)
    if not len(idx):
        return None
    order = idx[np.argsort((line.s[idx] - s_from) % line.L)]
    hard = order[line.R[order] < HARD_CORNER_R]
    if not len(hard):
        return None
    k = hard[0]
    return float((line.s[k] - s_from) % line.L), float(line.R[k]), int(k)


# ------------------------------------------------------------------------------------------------ AI speeds
def lateral_g(line):
    if line.v is None:
        return None
    return line.v ** 2 / np.maximum(line.R, 5.0) / 9.81


# ------------------------------------------------------------------------------------------------ sun
def world_yaw_of(direction_ac, placement):
    """UE world yaw (deg) of an AC-frame direction, through the build's placement.json (ac -> IR (x, -z, y) -> R -> UE (x, -y))."""
    d = np.asarray(direction_ac, np.float64)
    ir = np.array([d[0], -d[2], d[1]])
    w = ir @ np.asarray(placement["R"], np.float64).T
    return math.degrees(math.atan2(-w[1], w[0]))


def north_heading(line, bearing_deg, placement, span_m=60.0):
    """TrackConfiguration NorthHeading (the world yaw of true north) from the real compass bearing of the direction of travel at
    the S/F line: heading = world yaw of that direction - bearing. Checked on Sebring 2026-12-17: Ulmann straight yaw 66.54,
    bearing 270.1 -> 156.44 (OSM fit by hand 156.43)."""
    a, b = line.at(-span_m), line.at(span_m)
    d = line.P[b] - line.P[a]
    return round((world_yaw_of(d, placement) - float(bearing_deg)) % 360.0, 2)


# ------------------------------------------------------------------------------------------------ pit
def pit_limit_in(track, line):
    """Metres before the first stall where the pit lane has left the track (lane >= the track edge + 4 m away from the line)
    = where the pit wall starts and the speed limit belongs (RA: the limit 60 m before the first stall had cars hit the
    pit-wall nose at 160 km/h). None if it can't be told."""
    pit = track.get("pit") or {}
    lane = np.asarray(pit.get("lane") or [], np.float64).reshape(-1, 3)
    st = [s["p"] for s in pit.get("stalls") or [] if s.get("p")]
    if len(lane) < 4 or not st or not line.ok:
        return None
    seg = np.linalg.norm(np.diff(lane[:, [0, 2]], axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(seg)]
    ks = [int(np.argmin(np.linalg.norm(lane[:, [0, 2]] - np.asarray(p)[[0, 2]], axis=1))) for p in st]
    k_first = min(ks)
    i, lat, _ = line.lateral(lane[:, [0, 2]])
    edge = np.where(lat > 0, line.left[i], line.right[i])
    off = np.abs(lat) - edge
    away = np.where(off[:k_first + 1] > 4.0)[0]
    if not len(away):
        return None
    d = float(cum[k_first] - cum[away[0]])
    return round(d / 5.0) * 5.0 if d > 70.0 else None


def box_spots(track, dist=5.15):
    """Where the game's pit-box props go: behind each stall, away from the pit lane, ~5.15 m from the car (stock COTA)."""
    pit = track.get("pit") or {}
    lane = np.asarray(pit.get("lane") or [], np.float64).reshape(-1, 3)
    out = []
    if len(lane) < 2:
        return out
    for k, s in enumerate(pit.get("stalls") or []):
        if not s.get("p"):
            continue
        p = np.asarray(s["p"], np.float64)
        j = int(np.argmin(np.linalg.norm(lane[:, [0, 2]] - p[[0, 2]], axis=1)))
        away = p[[0, 2]] - lane[j][[0, 2]]
        nrm = float(np.linalg.norm(away))
        if nrm < 0.5:
            continue
        b = p[[0, 2]] + away / nrm * dist
        out.append((k, np.array([b[0], p[1], b[1]])))
    return out


# ------------------------------------------------------------------------------------------------ sun + race clock (2026-12-17)
# NOAA solar position (accurate to ~0.1 deg for 1950-2050), local clock time with the track's UTC offset (summer time baked in,
# like the game's TimeZone record value). Used by the Sky and time step (preview, sunset times) and rule P-23.
DEFAULT_TIMES = [[11, 0], [12, 0], [14, 0]]        # practice / qualifying / race start when the project sets none
DEFAULT_DATE = [2026, 6, 14]
TOD_LENGTH = 60                                    # minutes the race clock moves per stage when the event sets none


def sun_position(lat, lon, tz, date, hour, minute=0.0):
    """-> (elevation deg, compass azimuth deg: 0 north, 90 east) of the sun at local clock time."""
    import datetime as _dt
    y, mo, d = (int(x) for x in date)
    doy = _dt.date(y, mo, d).timetuple().tm_yday
    h = float(hour) + float(minute) / 60.0
    g = 2 * math.pi / 365.0 * (doy - 1 + (h - 12) / 24.0)
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g)
            - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    tst = h * 60.0 + eqt + 4.0 * float(lon) - 60.0 * float(tz)
    ha = math.radians(tst / 4.0 - 180.0)
    la = math.radians(float(lat))
    cz = math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)
    zen = math.acos(max(-1.0, min(1.0, cz)))
    el = 90.0 - math.degrees(zen)
    az = math.degrees(math.atan2(math.sin(ha), math.cos(ha) * math.sin(la) - math.tan(decl) * math.cos(la))) + 180.0
    return el, az % 360.0


def sunset(lat, lon, tz, date, elev=-0.833):
    """Local clock time (h, float) of sunset (sun below elev), or None (polar day / night): bisection on the afternoon."""
    f = lambda t: sun_position(lat, lon, tz, date, t)[0] - elev
    noon = max(range(0, 24 * 4), key=lambda k: sun_position(lat, lon, tz, date, k / 4)[0]) / 4
    a, b = noon, noon + 12
    if f(a) < 0 or f(b) > 0:
        return None
    for _ in range(40):
        m = (a + b) / 2
        a, b = (m, b) if f(m) > 0 else (a, m)
    return (a + b) / 2


def race_window(ev):
    """(start h, end h) on the race clock: the race session's start + (stages + 1) x the clock's minutes per stage."""
    t = (ev.get("times") or DEFAULT_TIMES)
    st = t[2] if len(t) > 2 else t[-1]
    start = float(st[0]) + float(st[1]) / 60.0
    n = len([x for x in (ev.get("stages") or []) if x]) + 1
    return start, start + n * float(ev.get("tod_length") or TOD_LENGTH) / 60.0
