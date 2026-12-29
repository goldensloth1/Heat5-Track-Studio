"""python -m studio [--browser] [--port N]: start the Track Studio (own window when PySide6 WebEngine is available,
otherwise the default browser)."""
import argparse
import sys

from . import graphics, server


def main():
    ap = argparse.ArgumentParser(prog="studio")
    ap.add_argument("--browser", action="store_true", help="open in the default web browser instead of the app window")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--serve", action="store_true", help="server only (no window)")
    ap.add_argument("--projects", help="use this projects folder (tests)")
    ap.add_argument("--project", help="open this project straight away (its id, e.g. lagunaseca)")
    ap.add_argument("--graphics", choices=graphics.MODES + ("next",), help="how the window is drawn (graphics.py); next = one way further")
    a = ap.parse_args()
    graphics.open_log()
    if a.projects:
        import os
        os.environ["H5TS2_PROJECTS"] = a.projects
    from . import myprojects
    myprojects.remember()
    httpd, port = server.serve(a.port)
    url = f"http://127.0.0.1:{port}/" + (f"#project={a.project}" if a.project else "")
    print(f"Heat 5 Track Studio: {url}", flush=True)
    if a.serve:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        return
    mode = "browser" if a.browser else graphics.choose(a.graphics)
    print("graphics:", mode, flush=True)
    if mode != "browser":
        graphics.prepare(mode)
        try:
            from .app import run_window
            sys.exit(run_window(url, mode))
        except ImportError as e:
            print("no app window:", e)
    import webbrowser
    import time
    webbrowser.open(url)
    if not a.browser:                    # no console to close the studio with
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, "The studio's own window can't be shown on this PC, so it opened in your web browser instead.\n\n"
                                         "Leave this message open while you use it. Press OK to close the studio.", "Heat 5 Track Studio", 0x40)
        return
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
