"""Port a track with no window, the way the home page + "Fix everything I can" + Build would:
python -I tools/headless_port.py ac <track folder> <layout|-> <project id> [--name "Shown name"]

1. import (studio.importers.run), 2. two passes of every automatic fix (fix.kind == 'auto', not info, not C-04: the editor's
fixAll), 3. the findings left, 4. build -> the mod zip in the finished-tracks folder.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from studio import h5build as B, paths  # noqa: E402
from studio.core import repair as RP, validate as V  # noqa: E402
from studio.core.project import Project  # noqa: E402

QUIET = {"C-04"}


def log(*a, **k):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["ac", "nr2003"])
    ap.add_argument("folder")
    ap.add_argument("layout")
    ap.add_argument("pid")
    ap.add_argument("--steps", help="build only these steps, e.g. bundle,verify,ui,mod (after a stopped build)")
    a = ap.parse_args()
    from studio.importers import run
    from studio import server
    dest = server.project_folder(a.pid)
    if os.path.exists(os.path.join(dest, "project.json")):
        log(f"project {a.pid} exists: opening it")
        pr = Project.open(dest)
    else:
        log(f"== Import {a.folder} ({a.layout}) as {a.pid}")
        layout = None if a.layout == "-" else a.layout
        pr = run.import_ac(a.folder, dest, a.pid, layout=layout, log=log) if a.kind == "ac" else run.import_nr2003(a.folder, dest, a.pid, log=log)
    try:
        log("== Fix everything I can")
        for p in range(2):
            for f in V.run(pr, app_settings=paths.load()):
                fx = f.get("fix") or {}
                if not fx.get("op") or fx.get("kind") != "auto" or f["severity"] == "info" or f["rule"] in QUIET:
                    continue
                try:
                    label, ch = RP.run(pr, fx)
                except Exception as e:
                    log(f"  fix {f['rule']} failed: {e}")
                    continue
                if ch:
                    pr.apply(label, ch)
                    log(f"  fixed {f['rule']}: {label}")
        left = [f for f in V.run(pr, app_settings=paths.load()) if f["severity"] != "info" and f["rule"] not in QUIET]
        for f in left:
            log(f"  left {f['rule']} ({f['severity']}{', blocks' if f.get('blocks') else ''}): {f['title']}: {f['text']}")
        log("== Build")
        t = time.time()
        res = B.build(pr, log=log, steps=a.steps.split(",") if a.steps else None)
        log(f"== Done in {time.time() - t:.0f} s: {res.get('zip')}")
    finally:
        pr.close()


if __name__ == "__main__":
    main()
