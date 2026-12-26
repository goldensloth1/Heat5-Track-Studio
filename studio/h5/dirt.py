"""Dirt tracks: raced in Heat 5's own Dirt series (its dirt late models, dirt tyres and surface), like Bristol Dirt or Eldora, and by
Cup, Xfinity and the Trucks on the game's own dirt truck (the chassis its Trucks run at Eldora: dirt tyres, springs and gearing).

What makes a track dirt for the game (as its own nine dirt tracks do it, 2026-12-23):
- the road collider's physic material: a name starting with "DirtTrack" is surface 6, the only thing the tyre code and the dirt
  clouds look at. It works on any geometry, nothing in the physics is tied to one track.
- the scene's track name (MGIProviderManager.m_trackname): which of the game's per-track tables the race uses (AI, driver ratings,
  setups, driving aids). The nine dirt names have them for the Dirt series; Eldora has them for the trucks as well.
- the scene's dirt chassis: DirtBanked, DirtFlat or DirtRoad.
- an AI lap for league 3 (Dirt).
The bundle under it can stay an asphalt one: the scene's art, collision, line and stalls are all replaced anyway.
No pit stops, and the Dirt series runs at most 24 cars: the game's own rules.

Stock cars on dirt (2026-12-25): every dirt table but Eldora's answers for any series (late model setups, which suit the dirt truck on
that track: raced with 24 - 40 cars on the game's Solebury, Bristol Dirt, Richmond Dirt and Jefferson, as clean as its Trucks at
Eldora). Eldora's has nothing for Cup and Xfinity, and the race would stop loading: our plugin gives them its Truck data
(slot.txt dirt_track = 1). The drivers' own dirt ratings are in the game for all three series.
"""
import math

import numpy as np

FIELD = 40                # Cup, Xfinity and Trucks; the game cuts the Dirt league to 24 by itself
LEAGUE = 3
MATERIAL = "DirtTrackPhysicMaterial"

# table: (chassis, AI lap in s, lap in m, top speed in m/s) of the game's dirt tracks; Charlotte, Las Vegas and Texas are one track
TABLES = {"RedRidge": ("DirtBanked", 14.362, 576.0, 50.2), "CharlotteDirt": ("DirtBanked", 15.638, 609.0, 49.5),
          "Eldora": ("DirtFlat", 15.902, 682.0, 52.9), "BristolDirt": ("DirtBanked", 16.764, 810.0, 56.9),
          "Solebury": ("DirtBanked", 18.371, 847.0, 56.0), "RichmondDirt": ("DirtFlat", 21.466, 1161.0, 61.8),
          "Jefferson": ("DirtRoad", 70.065, 3260.0, 69.1)}
TRUCK = ("Eldora", "EldoraTruck", 20.026 / 15.902)        # the table with trucks: their chassis, a truck's lap against a late model's

# pace.oval_lap's numbers for a dirt late model, fitted to the Dirt laps of Heat 5's six different dirt ovals (each one left out in
# turn: lap time off by 2.6 % on average, 5.1 % at worst; its dirt road course, not fitted, within 1 %). `bank` = how much of the
# banking counts: the cars slide through the corners, and steep Bristol is hardly faster in them than flat Charlotte.
PACE = dict(grip=15.635, grip_v2=5.651e-4, acc0=5.94, drag=3.644e-4, brake=12.0, vmax=65.125)
BANK = 0.317


def is_dirt(d):
    """Does this project race on dirt? The user's choice (Track details > Racing surface), else what the import found."""
    own = (d.get("settings") or {}).get("h5_surface")
    if own in ("dirt", "asphalt"):
        return own == "dirt"
    return (d.get("info") or {}).get("surface") == "dirt"


def lap(R, bank):
    from . import pace
    return pace.oval_lap(R, None if bank is None else np.asarray(bank) * BANK, PACE)


# banking in the corners of the game's dirt ovals (rise per metre across), from their own centre lines
BANKING = {"RedRidge": 0.17, "CharlotteDirt": 0.11, "Eldora": 0.14, "BristolDirt": 0.43, "Solebury": 0.15, "RichmondDirt": 0.21}


def corner_bank(R_curvature, bank):
    """The banking where the line turns (radius under 200 m): the median, uphill towards the outside"""
    k, b = np.asarray(R_curvature), np.asarray(bank, np.float64)
    m = k > 1 / 200
    return float(np.median(b[m])) if m.sum() > 10 else 0.0


def table(kind, lap_s, bank=None):
    """The game's dirt track whose tables fit best: the road course, or the oval with the nearest lap time (the driver ratings are
    measured against it, and it goes with the gearing) that isn't much steeper than this one. The cars' setups come with the table: on
    Bristol's, made for 23 degrees, they slid off flat Fayetteville and Volusia even alone (6 - 14 cars stuck a race, none on Eldora's)."""
    if kind == "road":
        return "Jefferson"

    def far(t):
        return abs(math.log(max(lap_s, 1.0) / TABLES[t][1])) + (0.5 * max(BANKING[t] - bank - 0.12, 0.0) if bank is not None else 0.0)
    return min(BANKING, key=far)


def plan(d, lap_s, bank=None):
    """-> what the scene and slot.txt need: table, chassis, that track's lap in s and m"""
    t = table((d.get("info") or {}).get("kind"), lap_s, bank)
    return dict(table=t, chassis=TABLES[t][0], lap_s=TABLES[t][1], lap_m=TABLES[t][2])


def event(short, length_mi):
    """The race a dirt track gets: Heat 5's own are 100 laps on its half miles, 80 at Richmond, 25 on the road course."""
    laps = 100 if length_mi < 0.65 else 80 if length_mi < 0.85 else int(min(80, max(10, round(55.0 / max(length_mi, 0.1)))))
    return dict(enabled=True, name=f"{short} {laps}", laps=laps, stages=[max(1, round(laps * 0.3)), max(2, round(laps * 0.6))])
