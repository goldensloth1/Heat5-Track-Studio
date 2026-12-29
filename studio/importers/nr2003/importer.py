"""NASCAR Racing 2003 track folder -> Track Studio project.

Inputs (a standard NR2003 track folder): <name>.dat (Papyrus archive: .ptf track, .3do objects, .mip textures),
track.ini (names, pit stalls / grid as dlong-dlat, pit lane settings), *.lp AI lines (raceline.lp, pit0.lp).
Frames: NR2003 is Z up, metres, right-handed = the iRacing frame; the project (AC frame) = (x, z, -y).
The track surface pieces keep NR2003's own textures (the road is NR2003's road, never a donor's).
"""
import collections
import glob
import io
import os
import re

import numpy as np

from ... import paths
from ...legacy import project_v1 as P
from ... import geometry as G
from ...legacy.ac_importer_v1 import finish_common
from . import ini as INI
from .dat import DatArchive
from .lp import read_lp
from .mip import read_mip, has_alpha, alpha_mode
from .skyline import cut_sky

# NR2003 surface names (descriptors.SURFACE_NAMES values, lower case) -> project surface keys
SURFACE_MAP = [
    (r"wall|barrier|fence|armco|tire", "WALL"),
    (r"pit.?stall|stall", "PITSTALL"),
    (r"pit", "PIT"),
    (r"apron", "APRON"),
    (r"rumble|curb|kerb|strip", "KERB"),
    (r"grass", "GRASS"),
    (r"sand", "SAND"),
    (r"gravel", "GRAVEL"),
    (r"dirt|soil|mud", "DIRT"),
    (r"concrete|cement", "CONCRETE"),
    (r"road|asphalt|track|tarmac|paint|line", "ROAD"),
]


SEEN = 8               # alpha from which a pixel's own colour counts (below it the pixel is invisible and its colour is filler)


def bleed(rgba, passes=12):
    """Spread the colour of visible pixels into the invisible ones around them (DXT1 stores those black): mipmaps and filtering
    then don't darken the edges of trees / fences / billboards. A pixel that can be seen at all keeps its own colour, and so does
    one too far from any visible pixel: until 1.0.4 everything under half alpha was repainted from the solid pixels, which turned a
    faint glow with no solid pixel at all (NR2003's light cones: white, alpha 0 - 46) black."""
    a = rgba[:, :, 3]
    if a.min() > 250:
        return rgba
    known = a >= SEEN
    col = rgba[:, :, :3].astype(np.float32) * known[..., None]
    H, W = known.shape
    for _ in range(passes):
        # the transparent pixels with an opaque neighbour (left, right, up, down; the picture wraps) take the mean of those
        # neighbours. Only that one-pixel rim is worked out each pass, with the sums made in the order they always were, so
        # the picture is the same to the last bit (whole-picture shifts took 23 of the 29 s Knoxville's textures need)
        y, x = np.nonzero(~known & (np.roll(known, 1, 1) | np.roll(known, -1, 1) | np.roll(known, 1, 0) | np.roll(known, -1, 0)))
        if not len(y):
            break
        s, n = np.zeros((len(y), 3), np.float32), np.zeros(len(y), np.float32)
        for yy, xx in ((y, (x - 1) % W), (y, (x + 1) % W), ((y - 1) % H, x), ((y + 1) % H, x)):
            s += col[yy, xx]
            n += known[yy, xx]
        col[y, x] = s / n[:, None]
        known[y, x] = True
    res = rgba.copy()
    fill = (a < SEEN) & known                     # invisible pixels a visible neighbour's colour has reached
    res[fill, :3] = np.clip(col[fill], 0, 255).astype(np.uint8)
    return res


def nr_to_ac(p):
    p = np.asarray(p, np.float64)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)


def face_up(pos, idx):
    """(x, y, z) -> (x, z, -y) is a rotation, so windings survive the frame change; drivable faces must point up (+y) for
    the physics encoder (stock IRPM triangles are CCW with normals up)."""
    a, b, c = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
    ny = np.cross(b - a, c - a)[:, 1]
    return np.where((ny < 0)[:, None], idx[:, [0, 2, 1]], idx)


CUTOUT = re.compile(r"people|crowd|person|spectator|(?<![a-z])fans?(?![a-z])|flagger|tree|bush|shrub", re.I)


def plane_grass(d):
    """the picture most of the track's own grass strips use, for the ground plane of a track whose grass has another name than usual
    (St. Petersburg: dgrass.mip; the plane was a plain light board, 3 km2 of it)"""
    c = collections.Counter()
    for o in d["objects"]:
        me = d["meshes"][o["mesh"]]
        if o.get("physics") == "GRASS" and (d["materials"].get(me.get("material")) or {}).get("texture"):
            c[me["material"]] += me.get("tris", 1)
    return c.most_common(1)[0][0] if c else None


WATER = re.compile(r"water(?!mel|proof|loo|ford|barr|tower|tank|truck)|(?<![a-z])(?:sea|lake|ocean|river|pond|lagoon|harbou?r)(?![a-z])", re.I)
SHEET = 2000.0        # m2: smaller flat pieces are no water worth a hole in the ground
CELL = 4.0            # m, the grid the ground plane is cut on


def is_water(name, picture=None):
    """a lake or the sea: by its picture's name, or by a clearly blue picture (its mean colour)"""
    if WATER.search(os.path.splitext(os.path.basename((name or "").replace("\\", "/")))[0]):
        return True
    if picture is None:
        return False
    r, g, b = picture
    return b > 1.35 * r and b > 1.1 * g


def heights_at(xs, zs, sheets, top=np.inf):
    """the highest of the sheets [(positions (n, 3) y up, triangles)] over every point of the grid xs, zs, not counting what is higher than top; -inf where there is none"""
    h = np.full((len(zs), len(xs)), -np.inf)
    dx, dz = xs[1] - xs[0], zs[1] - zs[0]
    for pos, idx in sheets:
        for a, b, c in pos[idx]:
            det = (b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0])
            if abs(det) < 1e-9:
                continue
            lo, hi = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
            i0, i1 = max(int(np.ceil((lo[0] - xs[0]) / dx - 1e-6)), 0), min(int(np.floor((hi[0] - xs[0]) / dx + 1e-6)) + 1, len(xs))
            j0, j1 = max(int(np.ceil((lo[2] - zs[0]) / dz - 1e-6)), 0), min(int(np.floor((hi[2] - zs[0]) / dz + 1e-6)) + 1, len(zs))
            if i1 <= i0 or j1 <= j0:
                continue
            X, Z = np.meshgrid(xs[i0:i1] - a[0], zs[j0:j1] - a[2])
            u = (X * (c[2] - a[2]) - Z * (c[0] - a[0])) / det
            v = ((b[0] - a[0]) * Z - (b[2] - a[2]) * X) / det
            y = np.where((u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6), a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1]), -np.inf)
            y[y > top] = -np.inf
            np.maximum(h[j0:j1, i0:i1], y, out=h[j0:j1, i0:i1])
    return h


def height_of(p, sheets, top=np.inf):
    """heights_at for single points (n, 2) x, z"""
    h = np.full(len(p), -np.inf)
    for pos, idx in sheets:
        for a, b, c in pos[idx]:
            det = (b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0])
            if abs(det) < 1e-9:
                continue
            X, Z = p[:, 0] - a[0], p[:, 1] - a[2]
            u, v = (X * (c[2] - a[2]) - Z * (c[0] - a[0])) / det, ((b[0] - a[0]) * Z - (b[2] - a[2]) * X) / det
            y = a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1])
            ok = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (y <= top)
            h[ok] = np.maximum(h[ok], y[ok])
    return h


def grow(m, r):
    """a mask grown by r cells all round (a disc)"""
    out = m.copy()
    H, W = m.shape
    for dj in range(-r, r + 1):
        w = int((r * r - dj * dj) ** .5)
        row = np.zeros_like(m)
        row[max(dj, 0):H + min(dj, 0)] = m[max(-dj, 0):H + min(-dj, 0)]
        c = np.concatenate([np.zeros((H, 1), np.int32), np.cumsum(row, 1, dtype=np.int32)], 1)
        i = np.arange(W)
        out |= c[:, np.minimum(i + w + 1, W)] > c[:, np.maximum(i - w, 0)]
    return out


def shore_for(stand, dry, reach=10):
    """The author's buildings and trees at land height, over water (St. Petersburg's hangars: they floated 1 m above it). -> how much land
    each grid point gets for them, 0..1 (over .5 = land): the ground they stand on, joined to the land when that is near"""
    r1 = grow(stand, 1)
    a = np.pad(dry | r1, reach)                                 # joined over the gaps up to 2 x reach ..
    b = np.pad(dry, reach)
    a, b = ~grow(~grow(a, reach), reach), ~grow(~grow(b, reach), reach)
    k = slice(reach, -reach)
    extra = (a & ~b)[k, k] | (r1 & ~dry)                        # .. but only those these things make
    f = (dry | extra).astype(float)
    for _ in range(2):                                          # a round edge, no steps
        p = np.pad(f, 1, mode="edge")
        f = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] + 2 * f) / 6
    return np.where(grow(extra, 1), f, 0.0)


def cut_water(x0, x1, z0, z1, level, water, land, stand=None, road=()):
    """The studio's ground plane lay over the track's own water, which is a little lower than the road (St. Petersburg: the whole bay was
    grass). -> the plane's pieces (polygons of x, z) without the places where the track's own water is what NR2003 shows, and the m2 cut away;
    None = no water under it. The edge follows the shore. Land over the water (water / land = sheets, see heights_at) keeps its grass, and so does
    what stands on it at land height (stand = points x, z; road = the track's own surface: sheets)."""
    if not water:
        return None
    nx, nz = max(int(np.ceil((x1 - x0) / CELL)), 1), max(int(np.ceil((z1 - z0) / CELL)), 1)
    xs, zs = np.linspace(x0, x1, nx + 1), np.linspace(z0, z1, nz + 1)
    w = heights_at(xs, zs, water, level)                        # a blue sky or roof over it is no water
    g = heights_at(xs, zs, land, level + .5)                    # a roof or a deck over the water is no land
    wet = w > g
    more = np.zeros_like(w)
    if stand is not None and len(stand):
        m = np.zeros_like(wet)
        i, j = np.rint((stand[:, 0] - xs[0]) / (xs[1] - xs[0])).astype(int), np.rint((stand[:, 1] - zs[0]) / (zs[1] - zs[0])).astype(int)
        ok = (i >= 0) & (i <= nx) & (j >= 0) & (j <= nz)
        m[j[ok], i[ok]] = True
        m &= w > -np.inf
        if m.any():
            more = shore_for(m, ~wet | (heights_at(xs, zs, road) > -np.inf))
    wet &= more <= .5

    def is_wet(p):
        a, b = (p[:, 0] - xs[0]) / (xs[1] - xs[0]), (p[:, 1] - zs[0]) / (zs[1] - zs[0])
        i, j = np.clip(a.astype(int), 0, nx - 1), np.clip(b.astype(int), 0, nz - 1)
        a, b = a - i, b - j
        e = (more[j, i] * (1 - a) + more[j, i + 1] * a) * (1 - b) + (more[j + 1, i] * (1 - a) + more[j + 1, i + 1] * a) * b
        return (e <= .5) & (height_of(p, water, level) > height_of(p, land, level + .5))

    n_wet = wet[:-1, :-1].astype(int) + wet[1:, :-1] + wet[:-1, 1:] + wet[1:, 1:]
    if (n_wet == 4).sum() * CELL * CELL < SHEET:
        return None
    out, left = [], n_wet == 0                                  # whole cells, joined to squares (long strips make many collision triangles)
    for k in (32, 16, 8, 4, 2, 1):
        H, W = nz // k, nx // k
        for j, i in np.argwhere(left[:H * k, :W * k].reshape(H, k, W, k).all((1, 3))) * k:
            left[j:j + k, i:i + k] = False
            out.append(np.array([(xs[i], zs[j]), (xs[i + k], zs[j]), (xs[i + k], zs[j + k]), (xs[i], zs[j + k])]))
    J, I = np.nonzero((n_wet > 0) & (n_wet < 4))                # cells on the shore: where each side crosses it, by halving
    dj, di = np.array([0, 0, 1, 1]), np.array([0, 1, 1, 0])
    P = np.stack([xs[I[:, None] + di], zs[J[:, None] + dj]], -1)
    W = wet[J[:, None] + dj, I[:, None] + di]
    X = np.zeros_like(P)
    k, e = np.nonzero(W != np.roll(W, -1, 1))
    dry, soaked = np.where(W[k, e, None], P[k, (e + 1) % 4], P[k, e]), np.where(W[k, e, None], P[k, e], P[k, (e + 1) % 4])
    for _ in range(7):
        m = (dry + soaked) / 2
        w_ = is_wet(m)
        dry, soaked = np.where(w_[:, None], dry, m), np.where(w_[:, None], m, soaked)
    X[k, e] = dry
    for q in range(len(P)):
        out.append(np.array([p for c in range(4) for p in ([P[q, c]] if not W[q, c] else []) + ([X[q, c]] if W[q, c] != W[q, (c + 1) % 4] else [])]))
    area = [abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))) / 2 for p in out]
    return [p for p, a in zip(out, area) if a > .02], float((x1 - x0) * (z1 - z0) - sum(area))


def hide_flat_people(d, missing):
    """A cut-out without its picture is a plain grey board where a crowd should stand (Homestead night: people_pit01.mip, 829 m2).
    Not drawn then. Anything a car can hit stays. -> how many"""
    gone = {k.lower() for k in missing if CUTOUT.search(os.path.basename(k.replace("\\", "/")))}
    n = 0
    for o in d["objects"]:
        if o.get("render", True) and not o.get("physics") and (d["meshes"][o["mesh"]].get("material") or "") in gone:
            o["render"] = False
            n += 1
    return n


def own_horizon(d, missing):
    """The scenery all round the track whose pictures only NR2003 itself has (Selinsgrove, Nogaro, the Rio oval: kilometres of plain grey):
    its ground gets the track's own grass, its upright panels are not drawn, so the sky is seen there. -> (ground pieces, panels)"""
    gone, grass, n, up = {k.lower() for k in missing}, plane_grass(d), 0, 0
    for o in d["objects"]:
        me = d["meshes"][o["mesh"]]
        m = me.get("material") or ""
        if not o.get("render", True) or o.get("physics") or m.lower() not in gone or not re.match(r"horiz", o.get("name") or "", re.I):
            continue
        if re.search(r"ground|grass|dirt|field", os.path.basename(m.replace("\\", "/")), re.I):
            if grass:
                me["material"] = grass
                n += 1
        else:
            o["render"] = False
            up += 1
    return n, up


def surface_key(name):
    n = (name or "").lower()
    for pat, key in SURFACE_MAP:
        if re.search(pat, n):
            return key
    return "ROAD"


class SharedObjects:
    """Models a track places but doesn't ship (NR2003's shared trackside objects): looked up as loose .3do files or inside
    any .dat in the NR2003 game folder (setting nr2003_game_dir), and in sibling track folders."""

    def __init__(self, game_dir, track_folder, log):
        self.loose, self.dats, self.mips = {}, [], {}
        # a download may bring NR2003's own shared files along, in a "shared" folder beside the track (Road America 2011: the dark asphalt
        # of its run-offs). Only that folder: another track's pictures have the same names
        near = [os.path.join(os.path.dirname(track_folder), f) for f in (os.listdir(os.path.dirname(track_folder)) if os.path.isdir(os.path.dirname(track_folder)) else [])
                if f.lower() == "shared"]
        for r in near + ([os.path.join(game_dir, "shared")] if game_dir else []):
            for dp, _, fns in os.walk(r):
                for f in fns:
                    if f.lower().endswith(".mip"):
                        k = os.path.relpath(os.path.join(dp, f), r).replace("/", "\\").lower()
                        self.mips.setdefault(k, os.path.join(dp, f))
                        self.mips.setdefault(f.lower(), os.path.join(dp, f))
        roots = [r for r in [*near, game_dir] if r and os.path.isdir(r)]
        for r in roots:
            for dp, dn, fns in os.walk(r):
                if dp[len(r):].count(os.sep) > 3:
                    dn[:] = []
                    continue
                for f in fns:
                    if f.lower().endswith(".3do"):
                        self.loose.setdefault(f.lower(), os.path.join(dp, f))
                    elif f.lower().endswith(".dat") and os.path.normcase(dp) != os.path.normcase(track_folder):
                        self.dats.append(os.path.join(dp, f))
        self._arc = {}
        if roots:
            log(f"NR2003 shared objects: {len(self.loose)} loose models, {len(self.dats)} archives in {roots[0]}")

    def _find(self, name):
        k = name.lower()
        if k in self.loose:
            return ("loose", self.loose[k])
        for p in self.dats:
            if p not in self._arc:
                try:
                    self._arc[p] = DatArchive(p)
                except Exception:
                    self._arc[p] = None
            a = self._arc[p]
            if a is not None and k in a.entries:
                return ("dat", a)
        return None

    def picture(self, name):
        """A shared texture's bytes, or None"""
        k = name.replace("/", "\\").lower()
        p = self.mips.get(k) or self.mips.get(k.rsplit("\\", 1)[-1])
        return open(p, "rb").read() if p else None

    def has(self, name):
        return self._find(name) is not None

    def read(self, name):
        kind, src = self._find(name)
        return open(src, "rb").read() if kind == "loose" else src.read(name)


class LooseFirst:
    """NR2003 loads a loose file in the track folder before the same name inside the .dat (Pyongyang ships its .ptf
    loose, with none in the archive)."""

    def __init__(self, arc, folder):
        self.arc = arc
        self.loose = {f.lower(): os.path.join(folder, f) for f in os.listdir(folder)
                      if not f.lower().endswith(".dat") and os.path.isfile(os.path.join(folder, f))}
        # the ground textures keep their folder's name (trackmat\\wall.mip), loose or packed
        sub = os.path.join(folder, "trackmat")
        self.packed = {("trackmat\\" + f).lower(): os.path.join(sub, f) for f in (os.listdir(sub) if os.path.isdir(sub) else [])}
        self.loose.update(self.packed)
        self.low = {n.lower(): n for n in arc.names()}

    def names(self):
        seen = {n.lower(): n for n in self.arc.names()}
        for k, p in self.loose.items():
            seen[k] = ("trackmat\\" if k in self.packed else "") + os.path.basename(p)
        return list(seen.values())

    def has(self, name):
        return name.lower() in self.loose or name.lower() in self.low

    def find(self, name):
        """The stored name for `name` (case-insensitive; a texture may be referenced with or without its folder:
        trackmat\\wall.mip), or None."""
        k = name.lower()
        if k in self.loose or k in self.low:
            return name
        b = k.replace("/", "\\").rsplit("\\", 1)[-1]
        if b in self.loose:
            return b
        if "trackmat\\" + b in self.loose:
            return "trackmat\\" + b
        for stored in self.low:
            if stored.replace("/", "\\").rsplit("\\", 1)[-1] == b:
                return self.low[stored]
        return None

    def read(self, name):
        p = self.loose.get(name.lower())
        if p:
            with open(p, "rb") as f:
                return f.read()
        return self.arc.read(self.low.get(name.lower(), name))


class NoArchive:
    """A track shipped with all its files loose and no .dat at all (Auburndale): NR2003 runs those too."""

    def names(self):
        return []

    def read(self, name):
        raise KeyError(name)


def open_track(folder):
    """-> (the .dat's path, or None when every file is loose; the files, loose ones first)"""
    p = find_dat(folder)
    from . import dat as DAT
    return p, LooseFirst(DAT.DatArchive(p) if p else NoArchive(), folder)


def find_dat(folder):
    base = os.path.basename(os.path.normpath(folder))
    cand = os.path.join(folder, base + ".dat")
    if os.path.exists(cand):
        return cand
    names = os.listdir(folder)                   # not glob: a folder named "Track [2021]" is a pattern to it
    dats = sorted((os.path.join(folder, n) for n in names if n.lower().endswith(".dat")), key=os.path.getsize, reverse=True)
    if not dats:
        if any(n.lower().endswith(".ptf") for n in names):
            return None
        raise FileNotFoundError(f"no .dat in {folder}")
    return dats[0]


# track.ini track_type (Papyrus): 0 = short oval (New Smyrna's comment), 1 - 3 = bigger ovals, 4 = super speedway
# (Pyongyang's comment), 5 = road course. Ovals under 0.8 mi are "short" whatever the number says.
KIND = {0: "short", 1: "oval", 2: "oval", 3: "oval", 4: "superspeedway", 5: "road"}
SKY = re.compile(r"(^|[_\-])n?sky|^sky|cloud", re.I)
SUITE = re.compile(r"sky[_\-]?(box|deck|suite|lounge|club|view|walk|bridge)", re.I)      # buildings: a skybox is a luxury suite at a race track


def sky_picture(name, pos=None):
    """Is this the picture of a sky dome or cloud layer? Something small called skybox or skydeck is a building."""
    name = os.path.basename((name or "").replace("\\", "/"))
    if not SKY.search(name):
        return False
    return not SUITE.search(name) or (pos is not None and len(pos) > 0 and float(np.ptp(np.asarray(pos, float)[:, :2], axis=0).max()) > 600.0)
MIN_STALLS = 40          # stalls NASCAR 26 needs for a full field (COTA's events run 40)
RACING = (1, 5)          # F_Section.surface codes of the racing surface (asphalt, asphalt.mip)


# F_Section.surface_kind = the material (named from the textures of 9,400 strips on six tracks)
PAVED = (1, 2, 3)        # asphalt, concrete / second asphalt, paint
KIND_KEY = {4: "GRASS", 6: "GRASS", 5: "DIRT", 7: "SAND", 12: "KERB"}


def stall_side(pit_lane):
    """Which side of the pit lane line the stalls are on, from a track.ini [ pit_lane_N ] section.
    lane_on_right = 1: the stalls are on the right of the line, 0: on its left.  So on all 59 pit lanes of 51 tracks
    (44 with 0, 15 with 1; stall dlat against the dlat of pit0.lp / pit1.lp at each stall).  Not set = right, as before.
    (Until 1.0.4 a 0 was read as "not set", so every track came out "right".)"""
    lor = INI.num(pit_lane, "lane_on_right", None)
    return "right" if lor is None or int(lor) else "left"


def camera_files(names, ptf_name, loose=()):
    """The folder's .cam files, the one NR2003 loads first: it is named like the track file (Texas 2020's .dat still holds
    "Texas 2017 Spring.cam", which sorts before the track's own loose Texas_2020.cam and was the one read until 1.0.4),
    then a loose file before one in the .dat, then by name."""
    own = os.path.splitext(ptf_name or "")[0].lower() + ".cam"
    cams = sorted(n for n in names if n.lower().endswith(".cam"))
    return sorted(cams, key=lambda n: (n.lower() != own, n.lower() not in loose))


def strip_key(sf):
    """F_Section -> project surface key. `surface` is the zone (1 track, 2 pit lane, 3 off track, 4 pit stalls, 5 apron /
    second track surface, 0 unset), `surface_kind` the material (1 asphalt, 2 concrete, 3 paint, 4 grass, 5 dirt, 6 grass,
    7 sand, 12 rumble strip)."""
    zone, kind = sf.get("surface"), sf.get("surface_kind")
    if kind in KIND_KEY:
        return KIND_KEY[kind]
    if kind in PAVED:
        if zone == 4:
            return "PITSTALL"
        if zone == 2:
            return "PIT"
        if zone == 1 or (zone == 5 and kind != 2):
            return "ROAD"
        return "APRON"
    return surface_key(str(sf.get("texture") or sf.get("surface_name") or ""))


def racing(f):
    """Is this F_Section strip part of the racing surface (paved, in the track zones)?"""
    if "_road" in f.f:                       # classify() has looked at the whole track (dirt ovals, odd zones)
        return f.f["_road"]
    return f.f["appearance"] is not None and f.f["surface"] in RACING and f.f["surface_kind"] in PAVED + (12,)


LOOSE = ("GRASS", "DIRT", "SAND")     # unpaved surface keys


def classify(cl, lp, log=print):
    """{strip name: surface key} for every floor strip, decided with the AI line instead of strip by strip:
    - strips past the walls nearest the LINE are not racing surface (the reference line, dlat 0, can lie 60 m away: Anderson)
    - dirt / grass ovals (Knoxville, Chili Bowl, grass Martinsville): the line runs on unpaved strips, so the unpaved track zone is ROAD
    - a strip the line itself runs along is ROAD whatever its zone says, and wherever its middle lies (Texas: the back straight's
      inside lane is one 117 m wide strip that reaches far past the inside wall)
    A track without an AI line (lp None) is read strip by strip as before: zones as coded, walls nearest the reference line."""
    keys, under = {}, {}
    n_seg = len(cl.segs)
    for i, s in enumerate(cl.segs):
        fs = s["node"].f["f_sections"]
        for j in range(len(fs) - 1):
            if fs[j].f["appearance"] is None:
                continue
            tex = fs[j].f["appearance"].f.get("texture")
            keys[i, j] = strip_key(dict(surface=fs[j].f["surface"], surface_kind=fs[j].f["surface_kind"], texture=tex.f["file"] if tex else None))
    own = dict(keys)                           # what each strip is by itself
    mid = {i: 0.0 for i in range(n_seg)}
    per_seg = np.zeros(n_seg, int)
    share, dirt = 0.0, False
    if lp is not None and len(lp["dlong"]):
        lat0, dl0 = np.asarray(lp["dlat"], float), np.asarray(lp["dlong"], float)
        # the line's own points (every 3 m) and one in the middle of every segment: a segment shorter than the line's step holds no
        # point of its own (Daytona RC's bus stop is 1 - 3 m segments: every other one stayed apron under the line)
        cen = np.array([s["s0"] + s["length"] / 2 for s in cl.segs])
        dl = np.r_[dl0, cen]
        lat = np.r_[lat0, np.interp(cen, dl0, lat0, period=float(cl.length))]
        k, tt = cl.locate(dl)
        k[len(dl0):] = np.arange(n_seg)
        loose = 0
        for n, (i, t, y) in enumerate(zip(k, tt, lat)):
            fs = cl.segs[i]["node"].f["f_sections"]
            b = [f.f["dlat"][0] + (f.f["dlat"][1] - f.f["dlat"][0]) * t for f in fs]
            for j in range(len(fs) - 1):
                if (i, j) in keys and min(b[j], b[j + 1]) <= y <= max(b[j], b[j + 1]):
                    under.setdefault((i, j), []).append(n)
                    loose += n < len(dl0) and keys[i, j] in LOOSE
                    break
        share = loose / max(len(dl0), 1)        # of the line's own points: the extra ones would count short segments twice
        dirt = share > 0.25
        per_seg = np.bincount(k, minlength=n_seg)
        sums = np.bincount(k, weights=lat, minlength=n_seg)
        mid = {i: float(sums[i] / per_seg[i]) for i in range(n_seg)}
    for (i, j), key in list(keys.items()):
        fs = cl.segs[i]["node"].f["f_sections"]
        zone = fs[j].f["surface"]
        if dirt and zone in RACING and key in LOOSE:
            key = "ROAD"
        on_line = len(under.get((i, j), ())) > 0.4 * max(per_seg[i], 1)
        if on_line and key in ("ROAD", "APRON", "PIT", "PITSTALL"):
            key = "ROAD"
        elif key == "ROAD" and beyond_walls(cl, {"name": f"seg{i:03d}_f{j}"}, mid[i]):
            # asphalt past the track's walls (Pyongyang's infield / paddock) is apron; grass and dirt there stay what they are
            key = own[i, j] if own[i, j] in LOOSE else "APRON"
        keys[i, j] = key
        fs[j].f["_road"] = key == "ROAD" or (key == "KERB" and zone in RACING)
    if dirt:
        log(f"unpaved racing surface: {share * 100:.0f}% of the AI line runs on dirt / grass: the track zone becomes racing surface")
        cl.unpaved = True
    return {f"seg{i:03d}_f{j}": v for (i, j), v in keys.items()}


def beyond_walls(cl, strip, line=0.0):
    """Is a surface strip (seg<NNN>_f<k>) outside the walls nearest the AI line (dlat `line`) in its segment?"""
    import re as _re
    m = _re.match(r"seg(\d+)_f(\d+)", strip.get("name") or "")
    if not m:
        return False
    si, fi = int(m.group(1)), int(m.group(2))
    try:
        node = cl.segs[si]["node"]
    except (IndexError, KeyError):
        return False
    fs = node.f["f_sections"]
    if fi + 1 >= len(fs):
        return False
    mid = (sum(fs[fi].f["dlat"]) + sum(fs[fi + 1].f["dlat"])) / 4.0
    walls = [sum(w.f["dlat"]) / 2.0 for w in node.f.get("w_sections") or [] if w is not None]
    right = [x for x in walls if x < line]
    left = [x for x in walls if x > line]
    lo = max(right) if right else -1e9
    hi = min(left) if left else 1e9
    return not (lo - 0.5 <= mid <= hi + 0.5)


# Heat 5's own pit lanes, measured on its 30 asphalt tracks (PitLine1 against WallEntry1 / WallExit1; work/agents/pit-lane-range):
# the lane starts 61 - 605 m before the entry wall (Talladega 605 m; at most 28% of the lap, Gateway) and ends 36 - 918 m after the
# exit wall (Las Vegas 918 m; at most 38%, Kentucky); it covers 16 - 82% of the lap (Bristol, Richmond), its two ends joining the
# track up to 91% of a lap apart. NR2003's merge points are the same idea (where cars leave / are back on the racing line: Kansas
# 753 / 830 m against Heat 5's own Kansas 366 / 850 m), so they are kept, inside that envelope.
RUN_IN_MOST = (600.0, 0.30)      # metres, share of the lap
RUN_OUT_MOST = (920.0, 0.40)
RUN_OUT_LEAST = (120.0, 0.15)    # Heat 5's own lanes go on 110 - 880 m after the pit road. Phoenix's road course and Croft (22 and 1 m) ended
                                 # before the wall beside them does: everybody leaving the pits turned into it and the field stood behind
RUN_IN_DEFAULT, RUN_OUT_DEFAULT = 250.0, 400.0     # no merge point in track.ini: about the median of the stock lanes
SF_PAST = 40.0                   # the lane crosses the S/F line (dlong 0) with at least this much on both sides


def pit_range(a, b, start, end, lap, most=0.85):
    """(from, to) dlong of the part of NR2003's pit line that becomes the pit lane.

    pit0.lp is a whole lap; merge_to (a) / merge_from (b) are where cars leave and rejoin the racing line, pit_lane_start / end the
    pit road itself (speed limit). The pit road always stays; the run-in before it and the run-out after it are NR2003's, but
    - a merge point just inside the pit road counts as no run (it is not most of a lap away),
    - never longer than Heat 5's own lanes (RUN_IN_MOST / RUN_OUT_MOST): Autumn Hill merges 1.35 km before its pits, Coca Cola
      2.7 km after them,
    - the whole lane at most `most` of a lap, cut evenly: the merges can lie over a lap apart (Anderson leaves the track at 300,
      pits from 445 round past S/F to 263 and joins at 323 = 828 m on an 805 m lap, read as a 23 m lane until 1.0.4; CMS 640 -> 669),
    - at least RUN_OUT_LEAST after the pit road, for the cars to get up to speed on and past the wall beside it,
    - long enough to cross the S/F line, which Heat 5 needs (Chili Bowl's ends 20 m before it, Wall Stadium's 117 m), when that
      fits inside the same envelope."""
    if not lap or start is None or end is None:
        return a, b
    core = (end - start) % lap
    before = (start - a) % lap if a is not None else RUN_IN_DEFAULT
    after = (b - end) % lap if b is not None else RUN_OUT_DEFAULT
    if before > max(lap - core, 0.6 * lap):    # the merge point lies just inside the pit road, not most of a lap before it
        before = 0.0
    if after > max(lap - core, 0.6 * lap):
        after = 0.0
    most_in, most_out = min(RUN_IN_MOST[0], RUN_IN_MOST[1] * lap), min(RUN_OUT_MOST[0], RUN_OUT_MOST[1] * lap)
    before, after = min(before, most_in), min(max(after, min(RUN_OUT_LEAST[0], RUN_OUT_LEAST[1] * lap)), most_out)
    room = max(0.0, most * lap - core)
    if before + after > room:
        before = min(before, max(room / 2, room - after))
        after = min(after, room - before)
    # S/F (dlong 0 = lap): inside the lane with SF_PAST m to spare, by lengthening the end that is nearer to it
    u0 = (start - before) % lap
    total = before + core + after
    if u0 + total < lap + SF_PAST or u0 > lap - SF_PAST:
        if u0 > lap - SF_PAST:                 # starts just before the line
            ways = [(SF_PAST - (lap - u0), 0.0)]
        else:                                  # run on past the line, or start before it: the shorter way first
            ways = sorted([(0.0, lap + SF_PAST - (u0 + total)), (u0 + SF_PAST, 0.0)], key=sum)
        for more_in, more_out in ways:
            if before + more_in <= most_in and after + more_out <= most_out and total + more_in + more_out <= 0.95 * lap:
                before, after = before + more_in, after + more_out
                break
    return (start - before) % lap, (end + after) % lap


def pick_pit_lane(cfg, has, lap):
    """N of the [ pit_lane_N ] section to port.  NR2003 tracks can have two: on the big ovals pit_lane_1 repeats a few stalls of the
    same row (Kansas, Kentucky, Texas, Indianapolis, Pocono), on WKC short tracks it is a second stall row across the same pit road
    (Oswego, Knoxville, Chili Bowl, Wall Stadium: lane_on_right 0 / 1, pit1.lp within 2 m of pit0.lp), and it can be a second pit
    road with its own line.  Heat 5 has ONE pit lane and its S/F line must cross it: lane 0, unless lane 0's pit road proper does
    not pass S/F and another lane with its own pit<N>.lp and stalls does."""
    def passes_sf(sec):
        s_, e_ = INI.num(sec, "pit_lane_start_dlong", None), INI.num(sec, "pit_lane_end_dlong", None)
        return s_ is not None and e_ is not None and bool(lap) and (0.0 - s_) % lap < (e_ - s_) % lap
    lanes = sorted(int(k[9:]) for k in cfg if re.match(r"pit_lane_\d+$", k))
    if not lanes or passes_sf(cfg.get("pit_lane_0", {})):
        return 0
    for n in lanes:
        sec = cfg[f"pit_lane_{n}"]
        if n and passes_sf(sec) and has(f"pit{n}.lp") and len(INI.stalls(sec)) >= 2:
            return n
    return 0


def dual_line(dlong, lat0, lat1, a, b, switch, lap, blend=15.0):
    """dlat of a pit lane that uses BOTH pit lines (track.ini `dual_switch_dlong`: "Transition point between using line 0 and line 1").
    Bristol with its two pit roads is one pit lane round the infield: pit0.lp runs through the back-stretch pit road and then stays on
    the racing surface along the front stretch (28 m from the front stalls), pit1.lp is on the track along the back and runs through
    the front pit road.  NR2003 drives line 0 from the pit entry to the switch and line 1 from there on, so that is the lane: line 0
    from `a` to the switch, line 1 from the switch to `b`, blended over up to `blend` m either side where the two lines run together
    (each line is discontinuous elsewhere, the dual_line<N>_ignorezone).  lat0 / lat1 = the two lines' dlat at `dlong`."""
    dlong, lat0, lat1 = (np.asarray(x, np.float64) for x in (dlong, lat0, lat1))
    off = np.mod(dlong - a, lap)
    sw = (switch - a) % lap
    if sw >= (b - a) % lap:                    # the switch is not on this stretch of lane: all of it is one line
        return lat1.copy() if (a - switch) % lap < (switch - b) % lap else lat0.copy()
    h = float(blend)
    while h > 0 and np.abs(lat0 - lat1)[np.abs(off - sw) <= h].max(initial=0.0) > 2.0:
        h -= 3.0
    w = np.clip((off - sw + h) / (2 * h), 0.0, 1.0) if h > 0 else (off >= sw).astype(np.float64)
    return lat0 * (1.0 - w) + lat1 * w


def row_offsets(dlong, lap):
    """Signed offsets (m) of every stall from the first along its row, added up stall to stall: the row may wrap S/F and may be
    longer than half the lap (Anderson: 23 stalls over 605 m of an 805 m lap; offsets folded into +-half a lap put the far end
    of the row on the wrong side of stall 0)."""
    step = np.mod(np.diff(np.asarray(dlong, float)) + lap / 2, lap) - lap / 2
    return np.r_[0.0, np.cumsum(step)]


def edges(cl, dlong, line_dlat):
    """(lo, hi) dlat of the contiguous racing-surface strips around the line at each dlong."""
    k, t = cl.locate(np.atleast_1d(np.asarray(dlong, float)))
    lo, hi = np.empty(len(k)), np.empty(len(k))
    for n, (i, tt, dl) in enumerate(zip(k, t, np.broadcast_to(line_dlat, k.shape))):
        fs = cl.segs[i]["node"].f["f_sections"]
        b = [f.f["dlat"][0] + (f.f["dlat"][1] - f.f["dlat"][0]) * tt for f in fs]
        spans = sorted((min(b[j], b[j + 1]), max(b[j], b[j + 1])) for j in range(len(fs) - 1) if racing(fs[j]))
        a_, b_ = dl - 4.0, dl + 4.0
        for x0, x1 in spans:            # merge the run containing the line
            if x0 <= dl + 0.05 and x1 >= dl - 0.05:
                a_, b_ = x0, x1
        for _ in range(len(spans)):
            for x0, x1 in spans:
                if x1 >= a_ - 0.05 and x0 < a_:
                    a_ = x0
                if x0 <= b_ + 0.05 and x1 > b_:
                    b_ = x1
        if b_ - a_ < 4.0:               # a sliver of asphalt between kerb and run-off strips (COTA 2021: 2 m under the line): as where none is
            a_, b_ = min(a_, dl - 4.0), max(b_, dl + 4.0)
        # never past a wall: the racing surface ends at the first wall either side of the line (Pyongyang's whole infield
        # is the same asphalt code, which made a 150 m wide S/F gate)
        wl = []
        for w in cl.segs[i]["node"].f.get("w_sections") or []:
            if w is None:
                continue
            dw = w.f["dlat"][0] + (w.f["dlat"][1] - w.f["dlat"][0]) * tt
            wl.append(dw)
        right = [x for x in wl if x < dl - 0.5]
        left = [x for x in wl if x > dl + 0.5]
        if right:
            a_ = max(a_, max(right))
        if left:
            b_ = min(b_, min(left))
        lo[n], hi[n] = a_, b_
    return lo, hi


def horizon_drop(parts, ground, margin=0.5):
    """Metres to lower the horizon model so that none of it lies over the track.  NR2003 draws the horizon first, behind everything
    whatever its height, so its flat ground may lie above the track: 3 - 7 m at Atlanta 2022, 2 - 4 m at Coca Cola Hump. In Heat 5 that
    is a ceiling over the cars.  parts = [(positions (n, 3) Z up, triangles)], ground = points of the track's own surface."""
    G_ = np.asarray(ground, np.float64).reshape(-1, 3)
    G_ = G_[::max(1, len(G_) // 3000)]
    over = -np.inf
    for pos, idx in parts:
        T = np.asarray(pos, np.float64)[np.asarray(idx, np.int64).reshape(-1, 3)]
        if not len(T) or not len(G_):
            continue
        near_ = ((T[..., :2].min(1) <= G_[:, :2].max(0)) & (T[..., :2].max(1) >= G_[:, :2].min(0))).all(1)
        for a, b, c in T[near_]:
            v0, v1, v2 = b[:2] - a[:2], c[:2] - a[:2], G_[:, :2] - a[:2]
            den = v0[0] * v1[1] - v1[0] * v0[1]
            if abs(den) < 1e-6:
                continue
            u = (v2[:, 0] * v1[1] - v1[0] * v2[:, 1]) / den
            w = (v0[0] * v2[:, 1] - v2[:, 0] * v0[1]) / den
            on = (u >= 0) & (w >= 0) & (u + w <= 1)
            if on.any():
                over = max(over, float((a[2] + u * (b[2] - a[2]) + w * (c[2] - a[2]) - G_[:, 2])[on].max()))
    return over + margin if over > -margin / 2 else 0.0


def default_events(cup_laps, short, lap_m=0.0):
    """The races of a fresh import: NR2003's default length for Cup, O'Reilly (Heat 5's Xfinity) 65 %, Truck 50 %, never more
    than the game's own longest race (rule D-12: Bristol's 500 laps gave an O'Reilly race of 325).

    Stages are the laps they END on, as everywhere in this studio (Track details, h5/ui.stages_of, Heat 5's stage1EndLap /
    stage2EndLap): 25 % and 50 % of each race. Until 1.0.4 this wrote stage LENGTHS, two equal numbers (62, 62 for 250 laps):
    Track details showed "Stage 1 = Stage 2", and the build, which wants two different end laps, fell back to exactly these
    25 % / 50 %, so no built race changes (tests/test_nr2003_events.py)."""
    try:
        laps = int(cup_laps or 100)
    except (TypeError, ValueError, OverflowError):
        laps = 100
    laps = max(1, laps)                              # default_event_laps = -1 in a track.ini is not a race

    def race(key, name, n):
        n = min(500 if key == "Cup" else 300, int(n))
        s1, s2 = max(1, round(n * 0.25)), max(2, round(n * 0.5))
        return {"enabled": True, "name": name, "laps": n, "stages": [s1, s2] if s2 < n else []}     # under 3 laps: no room for stages
    cup = f"{short} {int(round(laps * lap_m / 1609.34 / 50.0) * 50) or laps}" if lap_m else f"{short} 300"
    return {"Cup": race("Cup", cup, laps),
            "OReilly": race("OReilly", f"{short} 200", max(10, round(laps * 0.65))),
            "Truck": race("Truck", f"{short} 150", max(10, round(laps * 0.5))),
            "ARCA": dict(race("ARCA", f"{short} 100", max(10, round(laps * 0.35))), stages=[])}     # not a Heat 5 series: never built


def import_nr2003(store, folder, pid=None, log=print):
    from . import descriptors as DS
    folder = os.path.abspath(folder)
    dat_path, arc = open_track(folder)
    names = arc.names()
    # every track file may be loose in the folder or inside the .dat (New Smyrna keeps its .lp / .cam there); loose wins
    ini_text = INI.decode(arc.read("track.ini")) if arc.has("track.ini") else ""
    cfg = INI.parse(ini_text)
    tr = cfg.get("track", {})
    name = tr.get("track_name") or os.path.basename(folder)
    log(f"NR2003 track: {name} ({f'{os.path.basename(dat_path)}, {os.path.getsize(dat_path) / 1e6:.1f} MB' if dat_path else 'loose files, no .dat'})")
    notes = []
    # the track file NR2003 loads is named like the folder / the .dat (Daytona RC's .dat still holds an older
    # Daytona_Road_V8.ptf next to the loose Daytona_RC_20.ptf)
    ptfs = [n for n in names if n.lower().endswith(".ptf")]
    want = [os.path.basename(folder).lower() + ".ptf", os.path.splitext(os.path.basename(dat_path or folder))[0].lower() + ".ptf"]
    ptf_name = next((n for w in want for n in ptfs if n.lower() == w), None) or next(
        (n for n in ptfs if n.lower() in arc.loose), None) or (ptfs[0] if ptfs else None)
    if not ptf_name:
        raise ValueError("no .ptf track file in the folder or its .dat")
    pr = store.create(pid or os.path.basename(folder), name, {"kind": "nr2003", "path": folder, "dat": os.path.basename(dat_path) if dat_path else None})
    d = pr.d
    info = d["info"]
    ttype = int(INI.num(tr, "track_type", 0) or 0)
    length_m = None
    m = re.search(r"([\d.]+)\s*metres", ini_text)
    if m:
        length_m = float(m.group(1))
    info.update(name=name, short=tr.get("track_name_short") or name.split()[0], city=tr.get("track_city", ""),
                state=tr.get("track_state", ""), country="USA", num_turns=int(INI.num(tr, "track_num_turns", 4) or 4),
                kind=KIND.get(ttype, "road"))
    lm = re.search(r"([\d.]+)\s*(m|k)?", tr.get("track_length", ""), re.I)
    if lm:
        v = float(lm.group(1))
        # "3.574m" = miles, "5.8k" = kilometres; a bare number over 100 is metres (BullRing Park: 1686)
        info["length_mi"] = round(v / 1.60934 if (lm.group(2) or "").lower() == "k" else v / 1609.34 if v > 100 else v, 3)
    if info["kind"] in ("oval", "short") and info.get("length_mi"):
        info["kind"] = "short" if info["length_mi"] < 0.8 else "oval"

    # ---------------------------------------------------------------- textures
    tex_alpha = {}
    skies = []                                       # backdrop pictures whose painted sky was cut away
    missing_tex = collections.Counter()
    shared = SharedObjects(paths.get("nr2003_game_dir"), folder, log)

    def texture(mipname, backdrop=False):
        if not mipname:
            return None
        key = mipname.lower()
        if key in tex_alpha:
            return tex_alpha[key][0]
        rel = None
        stored = arc.find(mipname)
        raw = shared.picture(mipname) if stored is None else None
        if stored is None and raw is None:
            missing_tex[mipname] += 1
        else:
            try:
                mp = read_mip(arc.read(stored) if raw is None else raw)
                if mp.get("extra_levels"):
                    log(f"  texture {mipname}: {mp['width']} x {mp['height']} as its header says; {mp['extra_levels']} larger "
                        "level(s) after it are an older picture and are not used")
                from PIL import Image
                rel = "textures/" + re.sub(r"[^A-Za-z0-9_.-]", "_", os.path.splitext(mipname)[0]) + ".png"
                mode = alpha_mode(mipname, mp["rgba"])
                cut = cut_sky(mp["rgba"]) if backdrop and mode == "opaque" else None
                Image.fromarray(bleed(mp["rgba"] if cut is None else cut)).save(pr.tex_path(rel), "PNG", compress_level=3)
                if cut is not None:
                    mode = "cutout"
                    skies.append(mipname)
                tex_alpha[key] = (rel, mode)
                return rel
            except Exception as e:
                log(f"  texture {mipname}: {e}")
        tex_alpha[key] = (None, "opaque")
        return None

    def plain(colour):
        """A face with a colour of its own instead of a picture (the concrete of Montmelo's grandstands) -> its material's name"""
        rgb = [int(np.clip(round(x * 32) * 8, 0, 255)) for x in colour]
        name = "plain_%02x%02x%02x" % tuple(rgb)
        if name not in d["materials"]:
            from PIL import Image
            rel = f"textures/{name}.png"
            Image.new("RGB", (8, 8), tuple(rgb)).save(pr.tex_path(rel), "PNG")
            d["materials"][name] = {"texture": rel, "alpha": "opaque", "shader": "ksPerPixel"}
        return name

    def material_for(mipname, kind_hint=None, ground=None, colour=None, backdrop=False):
        if not mipname and colour is not None:
            return plain(colour)
        mname = (mipname or "untextured").lower()
        if mname not in d["materials"]:
            rel = texture(mipname, backdrop)
            mode = tex_alpha.get(mname, (None, "opaque"))[1] if rel else "opaque"
            alpha = {"glow": "blend"}.get(mode, mode)
            d["materials"][mname] = {"texture": rel, "alpha": alpha, "shader": "ksPerPixelAT" if alpha == "cutout" else "ksPerPixel",
                                     **({"glow": True} if mode == "glow" else {}), **({"ground": ground} if ground else {})}
        elif ground and not d["materials"][mname].get("ground"):
            d["materials"][mname]["ground"] = ground
        return mname

    def add_mesh(pos, idx, nrm, uv, mat):
        mid = f"m{len(d['meshes'])}"
        rel = f"meshes/{mid}.bin"
        if nrm is None:
            nrm = P.smooth_normals(np.asarray(pos, np.float32), np.asarray(idx))
        P.write_mesh(pr.tex_path(rel), pos, idx, nrm, uv)
        d["meshes"][mid] = {"file": rel, "material": mat, "verts": int(len(pos)), "tris": int(len(idx))}
        return mid

    water, land, placed = [], [], []      # the track's own wide flat pieces (sheets, see cut_water)

    def note_sheet(pos, idx, mat):
        from PIL import Image
        pos, idx = np.asarray(pos, np.float64), np.asarray(idx).reshape(-1, 3)
        n = np.cross(pos[idx[:, 1]] - pos[idx[:, 0]], pos[idx[:, 2]] - pos[idx[:, 0]]) / 2
        flat = np.abs(n[:, 1]) > .9 * np.maximum(np.linalg.norm(n, axis=1), 1e-9)
        if np.abs(n[flat, 1]).sum() < SHEET:
            return
        rel, mean = (d["materials"].get(mat) or {}).get("texture"), None
        if rel:
            try:
                with Image.open(pr.tex_path(rel)) as im:
                    mean = np.asarray(im.convert("RGB").resize((16, 16))).reshape(-1, 3).mean(0)
            except OSError:
                pass
        (water if is_water(mat, mean) else land).append((pos, idx[flat]))

    def add_obj(name, mesh, group, physics=None, render=True, matrix=None):
        d["objects"].append({"id": f"o{len(d['objects'])}", "name": name, "mesh": mesh, "group": group, "matrix": matrix,
                             "render": render, "physics": physics, "cast_shadows": True})

    # ---------------------------------------------------------------- the track (.ptf)
    log(f"parsing {ptf_name} ...")
    ptf = DS.load_ptf(arc.read(ptf_name))
    cl = ptf.get("centerline")
    rl_path = next((f for f in ("raceline.lp", "race.lp") if arc.has(f)), None)
    line_lp = read_lp(arc.read(rl_path), float(cl.length)) if rl_path else None
    strip_keys = classify(cl, line_lp, log)
    if getattr(cl, "unpaved", False):
        info["surface"] = "dirt"
        log("dirt track: it races with Heat 5's dirt physics (Track details > Racing surface)")
    n_surf = 0
    for k, s in enumerate(ptf.get("surfaces", [])):
        pos = nr_to_ac(s["positions"])
        idx = face_up(pos, np.asarray(s["indices"], np.int64).reshape(-1, 3)).astype(np.uint32)
        key = strip_keys.get(s.get("name")) or strip_key(s)
        ground = "grass" if key == "GRASS" else None
        mat = material_for(s.get("texture"), ground=ground)
        mid = add_mesh(pos, idx, None if s.get("normals") is None else nr_to_ac(s["normals"]), s.get("uvs"), mat)
        add_obj(s.get("name") or f"surface {k}", mid, "track surface", physics=key, render=True)
        n_surf += 1
    n_wall = 0
    for k, s in enumerate(ptf.get("walls", [])):
        pos = nr_to_ac(s["positions"])
        idx = np.asarray(s["indices"], np.uint32).reshape(-1, 3)
        mat = material_for(s.get("texture"))
        mid = add_mesh(pos, idx, None if s.get("normals") is None else nr_to_ac(s["normals"]), s.get("uvs"), mat)
        add_obj(s.get("name") or f"wall {k}", mid, "walls", physics="WALL", render=bool(s.get("texture")) or s.get("visible", True))
        n_wall += 1
    for k, s in enumerate(ptf.get("details", [])):
        pos = nr_to_ac(s["positions"]) + np.array([0.0, 0.02, 0.0])
        idx = face_up(pos, np.asarray(s["indices"], np.int64).reshape(-1, 3)).astype(np.uint32)
        mid = add_mesh(pos, idx, None, s.get("uvs"), material_for(s.get("texture")))
        add_obj(s.get("name") or f"decal {k}", mid, "track surface", render=True)
    log(f"track: {n_surf} surface pieces, {n_wall} wall pieces, {len(ptf.get('details', []))} decals")
    if (ptf.get("repaired") or {}).get("uvs"):
        log(f"  {ptf['repaired']['uvs']} track pieces store texture coordinates that are not numbers (a picture scale of 0): "
            "set from their other corners")

    # ---------------------------------------------------------------- trackside objects (.3do), instanced
    meshes_of = {}
    n_tso = 0
    skipped = collections.Counter()
    moving, broken = collections.Counter(), collections.Counter()
    for t in ptf.get("tsos", []):
        fn = t.get("file") or t.get("name")
        if t.get("path"):                 # flies / drives along a .pth path (helicopter, blimp, plane): no fixed place
            moving[fn] += 1
            continue
        if fn and SKY.search(os.path.basename(fn)) and not SUITE.search(os.path.basename(fn)):
            continue
        in_track = bool(fn) and arc.has(fn)
        if not fn or (not in_track and not shared.has(fn)):
            skipped[fn] += 1
            continue
        key = fn.lower()
        if key not in meshes_of:
            try:
                parts = DS.load_3do(arc.read(fn) if in_track else shared.read(fn))
            except Exception as e:
                log(f"  {fn}: {e}")
                parts = []
            fixed = collections.Counter()
            for mpart in parts:
                fixed.update(mpart.get("repaired") or {})
            if fixed:
                log(f"  {fn}: {fixed['normals']} normals and {fixed['uvs']} texture coordinates are not numbers in the file: "
                    "worked out from the faces around them")
            lst = []
            for j, mpart in enumerate(parts):
                if not len(mpart.get("indices", [])) or not mpart.get("default", True):
                    continue           # other LODs / switch states (night, pre-race, damage...)
                if sky_picture(mpart.get("texture"), mpart.get("positions")):
                    continue
                pos = nr_to_ac(mpart["positions"])
                idx = np.asarray(mpart["indices"], np.uint32).reshape(-1, 3)
                mat = material_for(mpart.get("texture"), colour=mpart.get("colour"))
                lst.append((add_mesh(pos, idx, None if mpart.get("normals") is None else nr_to_ac(mpart["normals"]), mpart.get("uvs"), mat),
                            mpart.get("name") or f"part{j}", pos, idx, mat))
            meshes_of[key] = lst
        M = np.eye(4)
        M[:3, :3] = np.asarray(t.get("matrix", np.eye(3)), np.float64) * float(t.get("scale", 1.0))
        M[:3, 3] = np.asarray(t["position"], np.float64)
        if not np.isfinite(M).all() or np.abs(M).max() > 2e5:                      # Nelson Ledges: a tree 3.5e31 m up
            broken[fn] += 1
            continue
        # NR2003 (x, y, z_up) world matrix -> AC frame: A = C M C^-1, C = (x, z, -y)
        C = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], np.float64)
        A = C @ M @ np.linalg.inv(C)
        col = A.T.reshape(-1).tolist()                      # column-major for the editor
        base = os.path.splitext(fn)[0]
        if meshes_of[key]:
            p = np.concatenate([q[2] for q in meshes_of[key]])
            placed.append(p @ A[:3, :3].T + A[:3, 3])
        for mid, pn, pos, idx, mat in meshes_of[key]:
            add_obj(f"{base}#{n_tso} {pn}", mid, base, matrix=col)
            if np.ptp(pos[:, 0]) * np.ptp(pos[:, 2]) >= SHEET:
                note_sheet(pos @ A[:3, :3].T + A[:3, 3], idx, mat)
        n_tso += 1
    # NR2003 models only grass strips beside the track: a ground plane under everything (visual; hide it in the editor if
    # unwanted) and the track's own horizon model, so NASCAR 26 (donor scenery hidden) shows no void
    allp = np.concatenate([np.asarray(s_["positions"])[:, :2] for s_ in ptf.get("surfaces", [])])
    lo_, hi_ = allp.min(0) - 400.0, allp.max(0) + 400.0
    zmin = min(float(np.asarray(s_["positions"])[:, 2].min()) for s_ in ptf.get("surfaces", [])) - 0.08
    gt = next((arc.find(c) for c in ("grass.mip", "trackmat\\grass.mip", "grass_01.mip", "grass_02.mip", "ground_n2k3.mip")
               if arc.find(c)), None) or plane_grass(d)
    nx, ny = 16, 16
    xs, ys = np.linspace(lo_[0], hi_[0], nx + 1), np.linspace(lo_[1], hi_[1], ny + 1)
    X, Y = np.meshgrid(xs, ys)
    gp = np.stack([X.ravel(), Y.ravel(), np.full(X.size, zmin)], -1)
    q = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1) for j in range(ny) for i in range(nx)] +         [(j * (nx + 1) + i, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for j in range(ny) for i in range(nx)]
    gpa = nr_to_ac(gp)
    gi = face_up(gpa, np.asarray(q, np.int64)).astype(np.uint32)
    plane = add_mesh(gpa, gi, np.tile([0.0, 1.0, 0.0], (len(gp), 1)), gp[:, :2] / 8.0, material_for(gt, ground="grass"))
    add_obj("ground plane", plane, "ground", render=True)
    hz = next((n for n in names if n.lower() == "horiz.3do"), None)
    if hz:
        try:
            # Heat 5 has its own sky; a dome also hides the track in the editor
            hz_parts = [(j, m_) for j, m_ in enumerate(DS.load_3do(arc.read(hz)))
                        if not sky_picture(m_.get("texture"), m_.get("positions")) and len(m_.get("indices", [])) and m_.get("default", True)]
            drop = horizon_drop([(m_["positions"], m_["indices"]) for _, m_ in hz_parts],
                                np.concatenate([np.asarray(s_["positions"]) for s_ in ptf.get("surfaces", [])]))
            if drop:
                log(f"  horizon: its ground lies over the track (NR2003 draws it behind everything): lowered by {drop:.1f} m")
            for j, mpart in hz_parts:
                pos = nr_to_ac(np.asarray(mpart["positions"], float) - [0.0, 0.0, drop])
                mid = add_mesh(pos, np.asarray(mpart["indices"], np.uint32).reshape(-1, 3), None, mpart.get("uvs"), material_for(mpart.get("texture"), colour=mpart.get("colour"), backdrop=float(np.ptp(pos[:, 1])) > 3.0))
                add_obj(f"horizon {j}", mid, "horizon", render=True)
                note_sheet(pos, mpart["indices"], d["meshes"][mid]["material"])
            if skies:
                log(f"  horizon: {len(skies)} pictures have a sky painted on them: cut away above the skyline, Heat 5's own sky is seen there")
        except Exception as e:
            log(f"  horizon: {e}")
    x0, z0 = gpa[:, [0, 2]].min(0)
    x1, z1 = gpa[:, [0, 2]].max(0)
    level = float(gpa[0, 1])
    stand = [p[p[:, 1] < level + 1.0][:, [0, 2]] for p in placed if abs(p[:, 1].min() - level - .08) < .35] if water else []
    road = [(nr_to_ac(s_["positions"]), np.asarray(s_["indices"], np.int64).reshape(-1, 3)) for s_ in ptf.get("surfaces", [])] if stand else []
    dry = cut_water(x0, x1, z0, z1, level, water, land, np.concatenate(stand) if stand else None, road)
    if dry:                               # the same mesh written again, so every other piece keeps its number
        pieces, m2 = dry
        at = np.cumsum([0] + [len(p) for p in pieces])
        xz, same = np.unique(np.round(np.concatenate(pieces) if pieces else np.zeros((3, 2)), 3), axis=0, return_inverse=True)
        gpa = np.stack([xz[:, 0], np.full(len(xz), gpa[0, 1]), xz[:, 1]], -1)
        gi = np.array([(k, k + c, k + c + 1) for k, p in zip(at, pieces) for c in range(1, len(p) - 1)] or [(0, 1, 2)], np.int64)
        gi = same.reshape(-1)[gi]
        gi = face_up(gpa, gi[(gi[:, 0] != gi[:, 1]) & (gi[:, 1] != gi[:, 2]) & (gi[:, 0] != gi[:, 2])]).astype(np.uint32)
        me = d["meshes"][plane]
        P.write_mesh(pr.tex_path(me["file"]), gpa, gi, np.tile([0.0, 1.0, 0.0], (len(gpa), 1)), np.stack([gpa[:, 0], -gpa[:, 2]], -1) / 8.0)
        me.update(verts=len(gpa), tris=len(gi))
        log(f"  water: {m2:.0f} m2 of the ground under the track are left open, so the track's own water is seen there")
    if broken:
        log(f"  {sum(broken.values())} placement(s) left out, their position is a broken number in the track file: {dict(broken)}")
    log(f"trackside objects: {n_tso} placements of {len(meshes_of)} models" + (f"; missing models: {dict(skipped)}" if skipped else ""))
    if skipped:
        top = ", ".join(f"{k} x{v}" for k, v in skipped.most_common(6))
        notes.append({"level": "info", "key": "shared_models",
                      "text": f"{sum(skipped.values())} object placements use {len(skipped)} models that are not in this track's files "
                              f"({top}{', ...' if len(skipped) > 6 else ''}): NR2003's own shared objects (cones, safety trucks, "
                              "lights), not part of the track download. The track is complete without them; to include them, set "
                              "the NR2003 game folder in Settings and import again."})
    if moving:
        notes.append({"level": "info", "key": "moving",
                      "text": f"{sum(moving.values())} moving objects were left out ({', '.join(sorted(moving))}): they fly or drive "
                              "along a path in NR2003 and have no fixed place."})
    if missing_tex:
        n, up = own_horizon(d, missing_tex)
        if n or up:
            log(f"horizon: its pictures are NR2003's own and not in the download: {n} pieces of ground got the track's grass, {up} upright panels are not drawn")
        n = hide_flat_people(d, missing_tex)
        if n:
            log(f"{n} people, flag and tree cut-outs are not drawn: their pictures are not in this track's files")
        top = ", ".join(sorted(missing_tex)[:6])
        notes.append({"level": "info", "key": "textures",
                      "text": f"{len(missing_tex)} textures are not in this track's files ({top}{', ...' if len(missing_tex) > 6 else ''}): "
                              "NR2003's shared skies / flags. Those parts are drawn plain."})

    # ---------------------------------------------------------------- lines, pits, grid, S/F (dlong / dlat -> xyz)
    def xyz(dlong, dlat, h=0.0):
        p = np.asarray(cl.dlong_dlat_to_xyz(np.asarray(dlong, np.float64), np.asarray(dlat, np.float64)), np.float64)
        if np.ndim(h) or h:
            p = p.copy()
            p[..., 2] = p[..., 2] + h
        return nr_to_ac(p)

    lap = float(cl.length) if hasattr(cl, "length") else (length_m or 0.0)
    nr_speed = None

    def line_at(dlong):
        """dlat of the AI line there (0 = the reference line when the track has no line)."""
        return float(np.interp(dlong % lap, line_lp["dlong"], line_lp["dlat"], period=lap)) if line_lp and lap else 0.0
    if rl_path:
        lp = line_lp
        pts = xyz(lp["dlong"], lp["dlat"])
        d["line"]["points"] = np.round(pts, 3).tolist()
        nr_speed = lp["speed"]
        # edges: the racing surface's dlat limits at each dlong (from the track's cross sections)
        if True:
            lo, hi = edges(cl, lp["dlong"], lp["dlat"])
            d["line"]["left"] = np.round(np.maximum(hi - lp["dlat"], 0.5), 2).tolist()
            d["line"]["right"] = np.round(np.maximum(lp["dlat"] - lo, 0.5), 2).tolist()
        log(f"AI line {os.path.basename(rl_path)}: {len(pts)} points every {lp['step']:.1f} m")
    n_pl = pick_pit_lane(cfg, arc.has, lap)
    pl = cfg.get(f"pit_lane_{n_pl}", {})
    pit_lp = f"pit{n_pl}.lp" if arc.has(f"pit{n_pl}.lp") else "pit0.lp"
    if n_pl:
        log(f"pit lane: track.ini's pit_lane_{n_pl} taken (pit_lane_0 does not pass the start / finish line, which Heat 5 needs)")
    if arc.has(pit_lp) and lap:
        lp = read_lp(arc.read(pit_lp), lap)
        a = INI.num(pl, "merge_to_pit_line_dlong", None) or INI.num(cfg.get("ai_track", {}), "pace_merge_to_pit_line_dlong", None)
        b = INI.num(pl, "merge_from_pit_line_dlong", None) or INI.num(cfg.get("ai_track", {}), "pace_merge_from_pit_line_dlong", None)
        dl = lp["dlong"]
        road = (INI.num(pl, "pit_lane_start_dlong", None), INI.num(pl, "pit_lane_end_dlong", None))
        a, b = pit_range(a, b, road[0], road[1], lap)
        if a is not None and b is not None:
            sel = (dl >= a) | (dl <= b) if a > b else (dl >= a) & (dl <= b)
            order = np.argsort(np.where(dl >= a, dl - a, dl + lap - a)) if a > b else np.argsort(dl)
            idx = [i for i in order if sel[i]]
        else:
            idx = list(range(len(dl)))
        lat = lp["dlat"]
        sw = INI.num(pl, "dual_switch_dlong", None)
        if sw is not None and a is not None and b is not None and arc.has("pit0.lp") and arc.has("pit1.lp"):
            # one pit lane on two pit lines (Bristol's front and back pit roads): line 0 up to the switch, line 1 after it
            two = [read_lp(arc.read(f), lap) for f in ("pit0.lp", "pit1.lp")]
            lat = dual_line(dl, *(np.interp(dl, q["dlong"], q["dlat"], period=lap) for q in two), a, b, sw % lap, lap)
            pit_lp = f"pit0.lp + pit1.lp (track.ini: both lines make this lane, line 1 from dlong {sw:.0f})"
        lane = xyz(dl[idx], lat[idx])
        d["pit"]["lane"] = np.round(lane, 3).tolist()
        log(f"pit lane {pit_lp}: {len(lane)} points (dlong {a} -> {b})")
        if None not in road and len(lane):
            # the pit road itself (NR2003's speed limit lines): where Heat 5's pit wall boxes go, not at the ends of the run-in / out
            zone = xyz(np.array(road) % lap, np.interp(np.array(road) % lap, dl, lat, period=lap))
            d["pit"]["zone"] = {"entry": np.round(zone[0], 3).tolist(), "exit": np.round(zone[1], 3).tolist()}
            log(f"pit road (speed limit) dlong {road[0]:.0f} -> {road[1]:.0f}; run-in {(road[0] - a) % lap:.0f} m, run-out {(b - road[1]) % lap:.0f} m")
    d["pit"]["speed_limit_mph"] = INI.num(pl, "speed_limit_mph", 45.0) or 45.0
    d["pit"]["side"] = stall_side(pl)
    def slots(S):
        """track.ini `dlong dlat angle` rows -> [{p, yaw}]: on the surface, turned `angle` radians from the track's
        direction (+ = towards the left; New Smyrna's stalls follow a pit road that bends away from the track)."""
        P3 = xyz(S[:, 0], S[:, 1])
        ahead = xyz((S[:, 0] + 2.0 * np.cos(S[:, 2])) % lap, S[:, 1] + 2.0 * np.sin(S[:, 2]))
        f = ahead - P3
        return [{"p": np.round(p, 3).tolist(), "yaw": float(np.arctan2(v[0], v[2]))} for p, v in zip(P3, f)]

    stalls = INI.stalls(pl)
    if stalls and lap:
        S = np.array([[s[0] % lap, s[1], s[2] if len(s) > 2 else 0.0] for s in stalls])
        if len(S) < MIN_STALLS:
            # a full field needs a stall per car. The track's own stay where they are painted, more follow in the row's gaps and at its
            # ends at the same spacing, on the pit road; a row too tight or a pit road too short for that is laid out evenly instead
            d0 = S[0, 0]
            rel = row_offsets(S[:, 0], lap)                              # signed offsets from stall 0 (the row may wrap S/F)
            o = np.argsort(rel)
            q = rel[o]
            a_, b_ = q[0], q[-1]
            pitch = min(float(np.median(np.diff(q))), 9.0) if len(q) > 2 else 0.0
            lo_, hi_ = a_ - 0.25 * lap, b_ + 0.25 * lap
            if None not in (INI.num(pl, "pit_lane_start_dlong", None), INI.num(pl, "pit_lane_end_dlong", None)):
                lo_ = a_ - (d0 + a_ - INI.num(pl, "pit_lane_start_dlong", None)) % lap
                hi_ = b_ + (INI.num(pl, "pit_lane_end_dlong", None) - d0 - b_) % lap
            new = G.more_in_row(q, MIN_STALLS, pitch, lo_ + 5.0, hi_ - 5.0) if pitch >= 5.5 and hi_ - lo_ < 0.95 * lap else []
            n_own = len(q)
            if n_own + len(new) >= MIN_STALLS:
                dl = np.r_[q, new]
                own = np.r_[np.ones(n_own, bool), np.zeros(len(new), bool)]
                k = np.argsort(dl)
                k = k[::-1] if rel[-1] < rel[0] else k
                dl, own = dl[k], own[k]
                log(f"pit stalls: {n_own} in track.ini, {len(new)} more in the same row ({pitch:.1f} m apart)")
            else:
                dl = np.linspace(b_, a_, MIN_STALLS) if rel[-1] < rel[0] else np.linspace(a_, b_, MIN_STALLS)
                own = np.zeros(MIN_STALLS, bool)
                log(f"pit stalls: {n_own} in track.ini -> {MIN_STALLS} along the same row ({abs(b_ - a_) / (MIN_STALLS - 1):.1f} m apart)")
            S = np.stack([np.mod(d0 + dl, lap), np.interp(dl, q, S[o, 1]), np.interp(dl, q, S[o, 2])], -1)
        else:
            own = np.ones(len(S), bool)
        d["pit"]["stalls"] = [x if k else dict(x, added=True) for x, k in zip(slots(S), own)]
        log(f"pit stalls: {len(stalls)}")
    grid = INI.stalls(cfg.get("starting_grid_0", {}))
    if grid and lap:
        d["grid"] = slots(np.array([[g[0] % lap, g[1], g[2] if len(g) > 2 else 0.0] for g in grid]))
    if lap:
        lo, hi = edges(cl, np.array([0.0]), np.array([line_at(0.0)]))
        a, b = xyz([0.0], [hi[0]])[0], xyz([0.0], [lo[0]])[0]
        d["sf"] = {"l": np.round(a, 3).tolist(), "r": np.round(b, 3).tolist()}
    # TV cameras (<track>.cam): each covers the stretch from its switch-in point to the next camera's
    cams = camera_files(names, ptf_name, arc.loose)
    if cams and lap:
        from .cam import read_cam
        cam_info = {}
        sets = read_cam(arc.read(cams[0]), lap, cam_info)
        for si, cs in enumerate(sets):
            for j, c in enumerate(cs):
                p = xyz([c["dlong"]], [c["dlat"]], c["height"])[0]
                aim = xyz([c["dlong"]], [line_at(c["dlong"])])[0]
                f = aim - p
                f = f / max(np.linalg.norm(f), 1e-9)
                nxt = cs[(j + 1) % len(cs)]
                d["cameras"].append({"set": f"TV{si + 1}", "p": np.round(p, 3).tolist(), "fwd": np.round(f, 4).tolist(),
                                     "fov": round(max(8.0, min(60.0, 60.0 * c["zoom"] * 4)), 1),
                                     "in": round(((c["dlong"] + c["switch"]) % lap) / lap, 4),
                                     "out": round(((nxt["dlong"] + nxt["switch"]) % lap) / lap, 4)})
        log(f"TV cameras {os.path.basename(cams[0])}: {' + '.join(str(len(c)) for c in sets) or 0} in {len(sets)} sets"
            + ("" if cam_info.get("layout") == "records" else
               f" (a camera file layout that is not known, version {cam_info.get('version')}: cameras found by their signature, some may be missing)")
            + (f"; {cam_info['skipped']} with values that are not numbers left out" if cam_info.get("skipped") else ""))
    sd = INI.floats(tr.get("starter_decision", ""))
    if sd and lap:
        d["settings"]["starter_decision"] = [round((lap - sd[0]) % lap, 1), round((lap - sd[1]) % lap, 1)]
    # races: NR2003's default length for Cup, shorter support races
    d["events"] = default_events(INI.num(tr, "default_event_laps", 100), info["short"], lap)
    # line speeds from the line's shape (the editor can tune them)
    if d["line"]["points"] and nr_speed is not None:
        d["line"]["speed"] = np.round(nr_speed, 3).tolist()       # kept by finish_common as the "source" reference curve
    d["notes"] = notes
    finish_common(pr, log)
    return pr
