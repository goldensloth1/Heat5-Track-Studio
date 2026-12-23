"""Base track (donor) for a Heat 5 port: the stock Heat 5 track whose bundle the port is written into (scene, physics / AI / setup
tables via its m_trackname, race components). The stock track itself stays untouched; the port is a new .sab in its own slot.

Every buildable asphalt stock track can be the base (data/h5_tracks.json, made by catalog.py). `pick` scores them against the project
the way the NASCAR 26 studio's donors.py does (kind, length, lap speed) plus what mattered in the hand-made Heat 5 ports: direction
and pit side (Laguna Seca picked the Roval for both), banking, and the bases already run in game.
"""
import json
import math
import os

import numpy as np

from . import catalog as CAT

OVAL_ORDER = {"short": 0, "oval": 1, "speedway": 2, "superspeedway": 3}
# bases an earlier port ran in game on (Hickory, Nashville, St. Pete, Laguna Seca)
PROVEN = {"martinsville": "Hickory", "gateway": "Nashville", "indianapolis_roval": "St. Petersburg", "charlotte_roval": "Laguna Seca"}
# race-event fallbacks for slot.txt (the loader takes the first listed track that has a race in a series): tracks with day events in
# Cup, Xfinity and Truck, by kind
FALLBACK = {"road": ["CharlotteRoval", "IndianapolisRoval", "Sonoma", "WatkinsGlen"], "short": ["Martinsville", "Richmond", "Bristol"],
            "oval": ["Kansas", "Charlotte", "Texas"], "speedway": ["Michigan", "Pocono", "Kansas"],
            "superspeedway": ["Talladega", "Daytona", "Michigan"]}
_cat = None


def catalog():
    global _cat
    if _cat is None:
        p = CAT.catalog_path()
        _cat = json.load(open(p, encoding="utf-8"))["tracks"] if os.path.exists(p) else []
    return _cat


def reload():
    global _cat
    _cat = None


def entry(did):
    for t in catalog():
        if t["bundle"] == did or (t.get("id") or "").lower() == str(did).lower():
            return t
    raise KeyError(did)


def project_facts(d):
    info = d.get("info") or {}
    L = d.get("line") or {}
    pts = L.get("points") or []
    sp = L.get("speed") or []
    length_m, avg, cw, bank = 0.0, None, bool(info.get("clockwise")), None
    if len(pts) > 2:
        P = np.asarray(pts, float)
        seg = np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1)
        length_m = float(seg.sum())
        if len(sp) == len(P):
            v = np.maximum(np.asarray(sp, float), 0.5)
            avg = length_m / float((seg / v).sum()) / 0.44704
        # AC frame (x, -z = right-handed y up): signed area in x / z; Heat 5 mirrors z, so CW here = CW there after the mirror
        area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 2], -1) - np.roll(P[:, 0], -1) * P[:, 2])
        cw = bool(area > 0)          # AC frame: positive x/z area = clockwise seen from above (y up, right-handed)
        if L.get("bank_deg") and len(L["bank_deg"]) == len(P):
            bank = float(np.percentile(np.abs(L["bank_deg"]), 98))
    length_mi = float(info.get("length_mi") or 0) or (length_m / 1609.344 if length_m else 1.5)
    kind = info.get("kind") or "road"
    if kind == "oval" and length_mi >= 1.9:
        kind = "speedway"
    if kind == "oval" and length_mi < 0.95:
        kind = "short"
    if kind == "superspeedway" and length_mi < 1.9 and (avg or 0) < 165:
        kind = "speedway"
    side = (d.get("pit") or {}).get("side") or "right"
    stalls = (d.get("pit") or {}).get("stalls") or []
    if stalls and len(pts) > 2:            # where the stalls really are (NR2003's ini flag can disagree)
        P = np.asarray(pts, float)
        lat = []
        for s_ in stalls:
            q = np.asarray(s_["p"], float)
            i = int(np.argmin(np.linalg.norm((P - q)[:, [0, 2]], axis=1)))
            t = P[(i + 1) % len(P)] - P[i - 1]
            # AC frame (right-handed, y up): left of travel t = (t.z, 0, -t.x)
            lat.append(float(np.dot(q - P[i], [t[2], 0.0, -t[0]])))
        side = "left" if np.median(lat) > 0 else "right"
    return dict(kind=kind, length_mi=length_mi, avg_mph=avg, clockwise=cw, pit_side=side, bank_deg=bank,
                stalls=len((d.get("pit") or {}).get("stalls") or []))


def score(t, f):
    """Lower is better. -> (score, [reasons]) or None when the base can't host this kind of track."""
    if not t.get("buildable"):
        return None
    road_p, road_d = f["kind"] == "road", t["kind"] == "road"
    if road_p != road_d:
        return None
    why, s = [], 0.0
    if not road_p:
        steps = abs(OVAL_ORDER.get(f["kind"], 1) - OVAL_ORDER.get(t["kind"], 1))
        s += 2.5 * steps
        if steps == 0:
            why.append(f"same kind of oval ({t['kind']})")
        if f["kind"] == "superspeedway" and t["kind"] == "superspeedway":
            s -= 1.0
            why.append("drafting-pack racing")
        if f.get("bank_deg") is not None:
            db = abs(math.tan(math.radians(min(f["bank_deg"], 40))) - math.tan(math.radians(min(t["bank_max_deg"], 40))))
            s += 2.0 * db
            if db < 0.06:
                why.append(f"similar banking ({t['bank_max_deg']:.0f} deg)")
    else:
        why.append("road course")
    dl = abs(math.log(max(f["length_mi"], 0.1) / max(t["length_mi"], 0.1)))
    s += 3.0 * dl
    if dl < 0.15:
        why.append(f"similar length ({t['length_mi']:.2f} mi)")
    if f["avg_mph"] and t.get("avg_mph"):
        dv = abs(math.log(max(f["avg_mph"], 20) / max(t["avg_mph"], 20)))
        s += 3.0 * dv
        if dv < 0.12:
            why.append(f"similar lap speed ({t['avg_mph']:.0f} mph average)")
    if f["clockwise"] == t["clockwise"]:
        why.append("same direction (" + ("clockwise" if t["clockwise"] else "anti-clockwise") + ")")
    else:
        s += 1.5
    if f["pit_side"] == t.get("pit_side"):
        why.append(f"pits on the {t['pit_side']} too")
    else:
        s += 0.8
    if t.get("concrete"):
        s += 0.4                                   # Dover / Bristol: tables tuned for concrete
    if t["bundle"] in PROVEN:
        s -= 0.6
        why.append(f"ran in game before ({PROVEN[t['bundle']]} port)")
    return s, why


def pick(d):
    f = project_facts(d)
    ranked = []
    for t in catalog():
        r = score(t, f)
        if r:
            ranked.append(dict(id=t["bundle"], name=t["display"], kind=t["kind"], length_mi=t["length_mi"], avg_mph=t.get("avg_mph"),
                               proven=t["bundle"] in PROVEN, score=round(r[0], 3), why=r[1], ready=CAT.extracted(t["bundle"]),
                               stalls=t.get("stalls")))
    if not ranked and catalog():           # nothing of the same kind: take the closest of any kind rather than none
        for t in catalog():
            if t.get("buildable"):
                g = dict(f, kind=t["kind"])
                r = score(t, g)
                if r:
                    ranked.append(dict(id=t["bundle"], name=t["display"], kind=t["kind"], length_mi=t["length_mi"], avg_mph=t.get("avg_mph"),
                                       proven=t["bundle"] in PROVEN, score=round(r[0] + 10, 3), why=["no base of the same kind"] + r[1],
                                       ready=CAT.extracted(t["bundle"]), stalls=t.get("stalls")))
    ranked.sort(key=lambda x: x["score"])
    return {"best": ranked[0]["id"] if ranked else None, "ranked": ranked, "facts": f}


class BaseChoiceError(RuntimeError):
    """The user's own base choice can't host this track: the message is for the user, shown as it is."""


def choice_problem(d):
    """What is wrong with the user's own base choice (settings.h5_donor_choice): None (no choice, or a usable one), else
    dict(name, text, stop).
    stop False: the choice is no base at all (a dirt track, a track whose bundle lacks what the build needs, a name this catalog
      doesn't know): the best fit is used, as it always was, and the build and the Build step now say so instead of "your choice".
    stop True: an oval chosen as the base of a road course: the build stops with this text. The automatic pick never does that
      (score), and the build can't make sense of it: lap, AI speeds and gearing are worked out from the base's own Cup lap, and an
      oval's lap has no braking to learn from. Base matrix 2026-12-23, one 2.5 km road course on every base: Cup ghost lap 38 to
      86 s on the 22 ovals (top speed up to 236 mph), 55 to 57 s on the 6 road courses.
    The other way round (a road course as the base of an oval) stays the user's call: a short oval came out within 6 % of its lap
    on Martinsville on all six road bases."""
    did = str((d.get("settings") or {}).get("h5_donor_choice") or "").strip()
    if not did:
        return None
    try:
        t = entry(did)
    except KeyError:
        what = "a dirt track, and Heat 5's dirt tracks" if did.lower() in CAT.DIRT else "not a Heat 5 track that"
        return dict(name=did, stop=False, text=f"your choice '{did}' is {what} can't be a base track")
    if not t.get("buildable"):
        why = "; ".join(t.get("problems") or []) or "its bundle lacks what the build needs"
        return dict(name=t["display"], stop=False, text=f"your choice {t['display']} can't be a base track ({why})")
    if project_facts(d)["kind"] == "road" and t["kind"] != "road":
        return dict(name=t["display"], stop=True,
                    text=f"the base track you chose, {t['display']}, is an oval and this track is a road course: lap times, AI speeds "
                         "and gearing are worked out from the base's own lap, and an oval's lap has no braking to learn from (they "
                         "come out far too fast or too slow). Pick a road course as the base track, or Automatic (Build step > "
                         "Build options > Base track)")
    return None


def resolve(d):
    """The base this project builds on: the user's choice (settings.h5_donor_choice) when it can host the track (choice_problem),
    else the best fit."""
    did = (d.get("settings") or {}).get("h5_donor_choice") or ""
    if did and not choice_problem(d):
        return entry(did)["bundle"]
    best = pick(d)["best"]
    if not best:
        raise RuntimeError("no Heat 5 base track available: run the catalog (python -m studio.h5.catalog)")
    return best


def ensure(did, log=print):
    """Re-extract a base whose bundle changed since the catalog was made (game update)."""
    if not CAT.extracted(did):
        log(f"  reading {did}.sab from the game (read-only) ...")
        CAT.extract(did, log=log)
        CAT.write_catalog()
        reload()
    return CAT.donor_dir(did)


def get(did):
    return entry(did)


# tracks with day races in Cup, Xfinity and Truck (the blank "every series" option lists them after the same-kind ones)
EVERY = ["Kansas", "Martinsville", "CharlotteRoval", "Talladega", "Michigan", "Richmond"]


def slot_donors(did, every=False):
    """slot.txt donor list: the base first (its races), then same-kind tracks with races in every series; with every = True also
    the other kinds, so the track joins every series whatever its base."""
    t = entry(did)
    out = [t["id"]] + [x for x in FALLBACK.get(t["kind"], []) if x != t["id"]]
    if every:
        out += [x for x in EVERY if x not in out]
    return out


def public_list():
    return [dict(id=t["bundle"], name=t["display"], kind=t["kind"], length_mi=t["length_mi"], stalls=t.get("stalls"),
                 buildable=t.get("buildable"), proven=t["bundle"] in PROVEN, problems=t.get("problems", [])) for t in catalog()]
