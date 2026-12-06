from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.score_shared import CANDIDATES, GROUP_OF, SharedScore, select_shared_inputs

ROOT = Path(__file__).resolve().parents[1]


def toy(seed=0, n=60):
    """Two environments. 'good' points the same way in both, 'flip' the opposite way,
    'twin' copies 'good', 'weak' is noise. Environment 'sim' sits at another level."""
    rng = np.random.default_rng(seed)
    env = np.array(["real"] * n + ["sim"] * n)
    y = np.tile([0, 1], n)
    good = y + rng.normal(0, 0.6, 2 * n)
    flip = np.where(env == "real", 1, -1) * y + rng.normal(0, 0.4, 2 * n)
    F = pd.DataFrame({"good": good, "flip": flip, "twin": good + rng.normal(0, 0.01, 2 * n),
                      "weak": rng.normal(size=2 * n), "low": -y + rng.normal(0, 0.8, 2 * n)})
    F.loc[env == "sim"] += 10.0
    return F, y, env


def test_inputs_that_flip_between_environments_are_dropped():
    F, y, env = toy()
    chosen = select_shared_inputs(F, y, env, k=5)
    assert "flip" not in chosen
    assert chosen["good"] == 1.0 and chosen["low"] == -1.0


def test_near_copies_are_not_chosen_twice():
    F, y, env = toy()
    chosen = select_shared_inputs(F, y, env, k=5)
    assert not ("good" in chosen and "twin" in chosen)


def test_one_labelled_environment_selects_on_that_one():
    F, y, env = toy()
    real = env == "real"
    chosen = select_shared_inputs(F[real], y[real], env[real], k=2)
    assert set(chosen) <= {"good", "twin", "flip", "low"}


def test_shared_score_is_centred_per_environment_and_ranks_quality():
    F, y, env = toy()
    model = SharedScore(k=2).fit(F, y, env)
    score = model.score(F, env)
    for name in ("real", "sim"):
        m = env == name
        assert abs(np.median(score[m]) - 50) < 15
        assert score[m][y[m] == 1].mean() > score[m][y[m] == 0].mean()


def test_every_candidate_has_a_group():
    assert set(CANDIDATES) == set(GROUP_OF)


@pytest.mark.skipif(not (ROOT / "data_sim").is_dir(), reason="sim data not present")
def test_candidates_are_finite_on_both_datasets():
    from src.data import load_dataset
    from src.score_shared import candidate_inputs
    episodes = load_dataset(ROOT / "data")[:3] + load_dataset(ROOT / "data_sim")[:3]
    F = pd.DataFrame([candidate_inputs(e) for e in episodes])
    assert list(F.columns) == list(CANDIDATES) and np.isfinite(F.to_numpy()).all()
