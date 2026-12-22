"""Paths and pinned inputs for the reported experiments."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LEAN = ROOT / "lean"
WORK = ROOT / "work"
MODEL = ROOT / "models" / "reprover"
MODEL_REPO = "kaiyuy/leandojo-lean4-tacgen-byt5-small"
MODEL_REVISION = "67a2c53cc36186fe8539d0a342fc42c50edc68fd"
MODEL_SHA256 = "769fc3b498785e2492b35da4ee3e92a9a48a386807f2885258d6a4340aa2473c"
