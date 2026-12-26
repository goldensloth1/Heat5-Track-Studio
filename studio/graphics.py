"""How the studio's window is drawn, and what happens when it stays blank.

The page is drawn by one program and shown by another, and on some PCs (two graphics chips, an old or broken driver, remote desktop) nothing
of it arrives: a black window, although everything runs. The window looks at itself after loading (app.py); when it is one flat colour the
studio starts again in the next of these ways and keeps the one that worked:

  normal    the graphics card draws everything
  safe      the window is put together without it, only the 3D view uses the graphics card
  software  nothing uses the graphics card (works anywhere, the 3D view is slow)
  browser   no window of its own: the page opens in the web browser

"Black window - start here.bat" (--graphics next) goes one way further by hand. Kept in %APPDATA%/H5TrackStudio2/graphics.txt.
"""
import os
import sys
import time

from . import __version__, paths

MODES = ("normal", "safe", "software", "browser")
FLAGS = {"safe": "--disable-gpu-compositing --use-gl=angle --use-angle=d3d11",
         "software": "--disable-gpu-compositing --use-gl=angle --use-angle=d3d11-warp"}
TRY = "H5TS_GRAPHICS_TRY"            # set for a start that tries the next way: not kept until it has shown something


def _file():
    return os.path.join(paths.APP_DIR, "graphics.txt")


def log_file():
    return os.path.join(paths.APP_DIR, "studio.log")


def saved():
    try:
        with open(_file(), encoding="ascii") as f:
            m = f.read().strip()
        return m if m in MODES else "normal"
    except (OSError, ValueError):
        return "normal"


def keep(mode):
    try:
        if mode == "normal":
            if os.path.exists(_file()):
                os.remove(_file())
            return
        os.makedirs(paths.APP_DIR, exist_ok=True)
        with open(_file(), "w", encoding="ascii") as f:
            f.write(mode)
    except OSError as e:
        print("graphics mode not kept:", e)


def after(mode, wrap=False):
    i = MODES.index(mode) + 1
    return MODES[i % len(MODES)] if wrap else MODES[min(i, len(MODES) - 1)]


def choose(asked=None):
    """The way this start uses. asked: --graphics (one of MODES, or "next"); picked by hand, so it is kept."""
    tried = os.environ.pop(TRY, None)
    if tried in MODES:
        return tried
    if asked:
        m = after(saved(), wrap=True) if asked == "next" else asked
        keep(m)
        return m
    return saved()


def prepare(mode):
    """Before Qt starts."""
    if mode in FLAGS:
        os.environ["QT_QUICK_BACKEND"] = "software"
        os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = (os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", "") + " " + FLAGS[mode]).strip()


def restart_env(mode, env=None):
    """The environment for the start that tries `mode`: without what this start's own mode has set."""
    e = dict(os.environ if env is None else env)
    for k in ("QT_QUICK_BACKEND", "QTWEBENGINE_CHROMIUM_FLAGS"):
        e.pop(k, None)
    e[TRY] = mode
    return e


def restart_args(argv):
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
        elif a == "--graphics":
            skip = True
        elif not a.startswith("--graphics="):
            out.append(a)
    return out


def blank(rgb):
    """Is this picture of the window (h x w x 3, 0..255) one flat colour?"""
    a = rgb.reshape(-1, 3).astype(int)
    return bool((abs(a - a[len(a) // 2]).max(1) > 6).mean() < 0.002)


def open_log():
    """The window runs without a console, so what it prints goes to studio.log (the last two starts)."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        os.makedirs(paths.APP_DIR, exist_ok=True)
        p = log_file()
        if os.path.exists(p) and os.environ.get(TRY) is None:
            os.replace(p, p + ".old")
        f = open(p, "a", encoding="utf-8", errors="replace", buffering=1)
    except OSError:                       # a second studio is open and has the log
        return
    sys.stdout = sys.stdout or f
    sys.stderr = sys.stderr or f
    print(f"--- Heat 5 Track Studio {__version__}, {time.strftime('%Y-%m-%d %H:%M:%S')}, Windows {sys.getwindowsversion().build}")
