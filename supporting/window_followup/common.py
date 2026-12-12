"""Fixed design and archived dependencies for the targeted follow-up."""
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
OLD = Path(os.environ.get("FISH_OLD", str(HERE.parent / "budget_confirmation"))).resolve()
sys.path.insert(0, str(OLD))

ENDPOINT = "9fec927cfbb3"
NEW_SEED = 78113107
LENGTHS = tuple(range(54, 62))
SECOND_TRIAL = {54, 55, 56, 59, 61}
WINDOWS = (6, 7, 8)

def trials(length):
    return (0, 1) if length in SECOND_TRIAL else (0,)
