"""Which materials of a track are its lights: a night race makes them glow, and a track that has some is offered one.

NR2003 and AC tracks say it only by name ("lights20", "clight_straight", "Musco_Light_B"), AC tracks with CSP also by a night-time
ksEmissive change (tags.csp_conditional). Car, start, pit and warning lights are not track lights."""
import re

LAMP = re.compile(r"(?<![a-z])(?:track|stadium|flood|spot|street|night|musco|pole|c|big|small|tall|front|back|turn|pit|field)?[ _\-]?"
                  r"(?:lights?|lites?|lamps?)(?![a-z])|floodl|musco|lightpole|light_?tower|lamp_?post|liteall", re.I)
NOT = re.compile(r"ambul|police|siren|truck|(?<![a-z])cars?(?![a-z])|vehicle|head|hdl|tail|brake|start|stop|warn|caution|traffic|signal|sky|high|day|_off|white|gr[ae]y|blue|green|red|yellow|brown|house|"
                 r"feather|shadow|shad(?![a-z])|ground|grass|wall|sign|board|flag|flash|pit_?(?:in|out|entry|exit)|pitlight", re.I)


def is_lamp(name):
    base = re.sub(r"\.\w{2,4}$", "", str(name or "").replace("\\", "/").split("/")[-1])
    return bool(LAMP.search(base)) and not NOT.search(base)


def night_change(m):
    """CSP switches this material's glow on by a condition (night)"""
    return any("ksEmissive" in (c.get("set") or {}) for c in (m.get("tags") or {}).get("csp_conditional") or [])


def find(scene):
    """-> (ids of the materials that are track lights, how many objects are drawn with them)"""
    used = {}
    for n in scene["nodes"].values():
        if n.get("kind") == "mesh" and n.get("material") and not n.get("deleted") and n.get("in_game", True):
            used.setdefault(n["material"], []).append(n.get("name"))
    mats = set()
    for mid, m in scene["materials"].items():
        names = used.get(mid)
        if not names or m.get("ground"):
            continue
        # by its own name, or every object with it is a light (the picture's name often says nothing)
        if m.get("glow") or night_change(m) or is_lamp(m.get("name")) or all(is_lamp(x) for x in names):
            mats.add(mid)
    return mats, sum(len(used[k]) for k in mats)
