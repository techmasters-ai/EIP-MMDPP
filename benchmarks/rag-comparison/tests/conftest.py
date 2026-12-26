"""The kit is no installed package: its folder goes on the path, from wherever pytest starts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
