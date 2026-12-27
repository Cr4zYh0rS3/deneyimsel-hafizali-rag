"""Run the system from inside this folder:  python run.py <command>   (python run.py --help for the list)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the folder that contains system/

from system.__main__ import main  # noqa: E402

main()
