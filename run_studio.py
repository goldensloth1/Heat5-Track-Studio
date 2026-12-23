"""Start Heat 5 Track Studio 2 (double-click H5TrackStudio2.bat, or: python run_studio.py [--browser])."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from studio.__main__ import main  # noqa: E402

if __name__ == "__main__":
    main()
