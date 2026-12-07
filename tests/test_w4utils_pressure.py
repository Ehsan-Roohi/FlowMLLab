"""Interior pressure-consistency metric of the Week-4 cavity labels (W4-v7.0)."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
sys.path.insert(0, str(ROOT))
import w4utils  # noqa: E402


def test_interior_mismatch_is_small_while_full_grid_value_is_wall_dominated():
    d = np.load(ROOT / "data/cavity_data.npz", allow_pickle=False)
    for k in range(len(d["Re"])):
        interior = w4utils.pressure_interior_mismatch(d["u"][k], d["v"][k], d["p"][k], d["Re"][k], d["x"], d["y"])
        assert 0.07 < interior < 0.09
        assert d["pressure_grad_rel_residual"][k] > 0.5


def test_interior_mismatch_matches_article_definition():
    f = np.load(ROOT / "results/article_validation/re1000_n129.npz", allow_pickle=False)
    value = w4utils.pressure_interior_mismatch(f["u"], f["v"], f["p"], float(f["Re"]), f["x"], f["y"])
    assert abs(value - 0.06621003586163517) < 1e-12
