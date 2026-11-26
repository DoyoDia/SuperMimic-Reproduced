"""Which robot's data the tests use (SM_ROBOT): G1 -> LAFAN1 clips by name, Q1 -> every clip in data/npz/q1."""

from pathlib import Path

from supermimic.robots import ROBOT

ROOT = Path(__file__).resolve().parents[1]
NPZ = ROOT / ("data/npz/lafan1" if ROBOT == "g1" else f"data/npz/{ROBOT}")


def clips(names):
    return names if ROBOT == "g1" else None
