"""Share zip of Heat 5 Track Studio -> dist/Heat5TrackStudio_<date>.zip (top folder "Heat 5 Track Studio").

Holds only what runs the studio: the .bat, run_studio.py, requirements.txt, setup/, studio/ and share/README.txt.
Never: projects/, work/ (stock tracks extracted from the user's game), runtime/, tests/, tools/, caches, dev-only self-tests.
"""
import os
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOP = "Heat 5 Track Studio"
FILES = ["Heat 5 Track Studio.exe", "Heat 5 Track Studio.bat", "Black window - start here.bat", "run_studio.py", "requirements.txt", "version.txt"]
DIRS = ["setup", "studio"]
SKIP_DIRS = {"__pycache__", ".pytest_cache"}
SKIP_FILES = {os.path.normcase(os.path.join("studio", "importers", "nr2003", "selftest.py"))}
SKIP_EXT = {".pyc", ".pyo", ".log"}


def _private_words():
    """words that must never ship (your name, folders...): tools/private_words.txt, kept only in the developer copy"""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "private_words.txt")
    try:
        return [w.strip().lower() for w in open(p, encoding="utf-8") if w.strip()]
    except OSError:
        return []


def members():
    for f in FILES:
        yield os.path.join(ROOT, f), f
    yield os.path.join(ROOT, "share", "README.txt"), "README.txt"
    for f in ("LICENSE", "CREDITS.md", "CHANGELOG.md"):          # repo root in the GitHub copy, github/ in the developer copy
        yield (os.path.join(ROOT, f) if os.path.exists(os.path.join(ROOT, f)) else os.path.join(ROOT, "github", f)), f
    for d in DIRS:
        for r, ds, fs in os.walk(os.path.join(ROOT, d)):
            ds[:] = sorted(x for x in ds if x not in SKIP_DIRS)
            for f in sorted(fs):
                full = os.path.join(r, f)
                rel = os.path.relpath(full, ROOT)
                if os.path.splitext(f)[1].lower() in SKIP_EXT or os.path.normcase(rel) in SKIP_FILES:
                    continue
                yield full, rel


def main():
    out_dir = os.path.join(ROOT, "dist")
    os.makedirs(out_dir, exist_ok=True)
    ver = open(os.path.join(ROOT, "version.txt"), encoding="utf-8").read().strip()
    out = os.path.join(out_dir, "Heat5TrackStudio.zip")       # the release asset name the updater looks for (setup/update.json)
    for old in os.listdir(out_dir):                             # older dated share zips
        if old.startswith("Heat5TrackStudio_") and old.endswith(".zip"):
            os.remove(os.path.join(out_dir, old))
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for full, rel in members():
            z.write(full, TOP + "/" + rel.replace(os.sep, "/"))
            n += 1
            if not os.path.dirname(rel):                        # the top folder's files a second time: studio/__init__.py finish_update()
                z.write(full, TOP + "/setup/root/" + rel)
    # self-check: nothing private, everything needed
    names = zipfile.ZipFile(out).namelist()
    bad = [x for x in names if any(s in x.lower() for s in ("/projects/", "/work/", "/runtime/", "/tests/", "__pycache__", "selftest.py"))]
    need = [TOP + "/" + x for x in ("Heat 5 Track Studio.exe", "Heat 5 Track Studio.bat", "setup/icon.ico", "run_studio.py", "requirements.txt", "setup/launch.ps1", "setup/update.json", "version.txt", "LICENSE", "README.txt",
                                    "studio/data/plugin/H5TrackStudio.LapRecorder.dll", "studio/data/plugin/H5TrackStudio.TrackAI.dll")]
    miss = [x for x in need if x not in names]
    priv = []
    for x in names:
        if x.endswith((".py", ".js", ".ps1", ".html", ".json", ".txt", ".bat", ".css", ".md", ".exe", ".dll")):
            raw = zipfile.ZipFile(out).read(x).lower()
            t = raw.decode("utf-8", "ignore") + raw.decode("utf-16-le", "ignore")
            if any(s in t for s in _private_words()):
                priv.append(x)
    print(f"version {ver}")
    print(f"{out}: {n} files, {os.path.getsize(out) / 1e6:.1f} MB")
    if bad or miss or priv:
        print("PROBLEMS:", {"bad": bad, "missing": miss, "private text": priv})
        sys.exit(1)
    print("check: ok (no projects / work / runtime / tests / caches / private paths)")


if __name__ == "__main__":
    main()
