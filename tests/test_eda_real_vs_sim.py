from pathlib import Path

import pytest

from experiments.eda_real_vs_sim import working_side
from src.data import load_dataset

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "data_sim").is_dir(), reason="sim data not present")
def test_real_uses_left_hand_and_sim_uses_right_hand():
    assert {working_side(e) for e in load_dataset(ROOT / "data")} == {"l"}
    assert {working_side(e) for e in load_dataset(ROOT / "data_sim")} == {"r"}
