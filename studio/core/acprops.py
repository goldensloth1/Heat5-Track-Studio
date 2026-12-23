"""AC material light values (ksAmbient / ksDiffuse / ksEmissive ...) back from the track's own kn5 files.

2026-12-21 (user: "the infield and lighting issues were not fixed"): AC tracks pair dark textures with strong light values (Sebring:
campers and roads ~35/255 with ksAmbient / ksDiffuse 0.6-0.7, tents ~130/255 with 0.2-0.3), so a view that ignores them draws the
infield near black. Projects brought over from the first studio (convert_v1) lost them; this reads them again.
"""
import os

KEEP = ("ksAmbient", "ksDiffuse", "ksEmissive", "ksSpecular", "ksSpecularEXP", "ksAlphaRef", "magicMult")


def changes(scene, ac_folder, log=print):
    """-> list of scene changes filling missing props of kn5 materials from the kn5 files in ac_folder."""
    if not ac_folder or not os.path.isdir(ac_folder):
        return []
    from ..importers.ac import kn5
    want = {}
    for mid, m in scene["materials"].items():
        src = m.get("src") or {}
        if src.get("kind") == "kn5" and src.get("file") and not (m.get("props") or {}).get("ksAmbient"):
            want.setdefault(src["file"], []).append((mid, src.get("name") or m.get("name")))
    ch = []
    for f, items in want.items():
        p = os.path.join(ac_folder, f)
        if not os.path.isfile(p):
            continue
        try:
            d = kn5.read(p)
        except Exception as e:                    # noqa: BLE001 - a broken extra kn5 must not stop the rest
            log(f"  {f}: {e}")
            continue
        by = {m["name"]: m for m in d["materials"]}
        for mid, name in items:
            m = by.get(name)
            if not m:
                continue
            props = dict(scene["materials"][mid].get("props") or {})
            props.update({k: float(v) for k, v in (m.get("props") or {}).items() if k in KEEP and v is not None})
            ch.append({"doc": "scene", "path": ["materials", mid, "props"], "old": scene["materials"][mid].get("props"), "new": props})
    if ch:
        log(f"AC light values read back for {len(ch)} materials")
    return ch
