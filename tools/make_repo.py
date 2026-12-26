"""Copy the studio's public files into the GitHub repository folder (default: ../heat5-trackstudio-github), replacing what is there
(the .git folder is kept). Then commit there. Publishing is a separate, manual step (docs in RELEASING.md).

    python -I tools/make_repo.py [repo folder]
"""
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(os.path.dirname(ROOT), "heat5-trackstudio-github")
FILES = ["Heat 5 Track Studio.exe", "Heat 5 Track Studio.bat", "Black window - start here.bat", "run_studio.py", "requirements.txt", "version.txt", "share/README.txt",
         "tools/make_share_zip.py", "tools/make_repo.py", "tools/headless_port.py",
         "tools/trackai_addon/H5TrackStudio.TrackAI.cs", "tools/trackai_addon/Starter.cs", "tools/trackai_addon/build.sh",
         "tools/laprecorder/H5TrackStudio.LapRecorder.cs", "tools/laprecorder/build.sh",
         "tools/launcher/Launcher.cs", "tools/launcher/build.sh"]
ROOT_DOCS = ["README.md", "LICENSE", "CREDITS.md", "CHANGELOG.md", "RELEASING.md", ".gitignore"]     # from github/
DIRS = ["setup", "studio"]
SKIP_DIRS = {"__pycache__", ".pytest_cache"}
SKIP_FILES = {os.path.normcase("studio/importers/nr2003/selftest.py")}
SKIP_EXT = {".pyc", ".pyo", ".log"}
def _private_words():
    """words that must never ship (your name, folders...): tools/private_words.txt, kept only in the developer copy"""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "private_words.txt")
    try:
        return [w.strip().lower() for w in open(p, encoding="utf-8") if w.strip()]
    except OSError:
        return []


PRIVATE = _private_words()


def members():
    for f in FILES:
        yield f
    for d in DIRS:
        for r, ds, fs in os.walk(os.path.join(ROOT, d)):
            ds[:] = sorted(x for x in ds if x not in SKIP_DIRS)
            for f in sorted(fs):
                rel = os.path.relpath(os.path.join(r, f), ROOT).replace(os.sep, "/")
                if os.path.splitext(f)[1].lower() not in SKIP_EXT and os.path.normcase(rel) not in SKIP_FILES:
                    yield rel


def main():
    os.makedirs(DEST, exist_ok=True)
    for x in os.listdir(DEST):                       # start clean, keep the git history
        if x != ".git":
            p = os.path.join(DEST, x)
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    bad, n = [], 0
    pairs = [(os.path.join(ROOT, m), m) for m in members()] + [(os.path.join(ROOT, "github", f), f) for f in ROOT_DOCS]
    for src, rel in pairs:
        dst = os.path.join(DEST, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        n += 1
        if rel.endswith((".py", ".js", ".ps1", ".html", ".json", ".txt", ".bat", ".css", ".md", ".cs", ".sh")):
            t = open(src, encoding="utf-8", errors="ignore").read().lower()
            hit = [s for s in PRIVATE if s in t]
            if hit:
                bad.append((rel, hit))
    print(f"{n} files -> {DEST}")
    if bad:
        print("PRIVATE TEXT FOUND:", bad)
        sys.exit(1)
    print("check: ok (no private names or paths)")


if __name__ == "__main__":
    main()
