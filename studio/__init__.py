"""Heat 5 Track Studio. The version is version.txt in the studio folder (the launcher's updater compares it with the newest
GitHub release)."""
import os as _os


def _version():
    try:
        with open(_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "version.txt"), encoding="utf-8") as f:
            return f.read().strip() or "dev"
    except OSError:
        return "dev"


__version__ = _version()
