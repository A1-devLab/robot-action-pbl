from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.classify import EqualWeightClassifier
from src.score_env import POOLED, EnvironmentScore, environments

ROOT = Path(__file__).resolve().parents[1]
DIRECTIONS = {"a": 1.0, "b": -1.0}


def two_environments(seed=0):
    """Same quality spread in both environments, but env 'sim' sits at a different level."""
    rng = np.random.default_rng(seed)
    F = pd.DataFrame(rng.normal(size=(80, 2)), columns=["a", "b"])
    env = np.array(["real"] * 40 + ["sim"] * 40)
    F.loc[env == "sim", "a"] -= 5.0          # sim much lower in a (a: larger = better)
    F.loc[env == "sim", "b"] += 5.0          # and much higher in b (b: smaller = better)
    return F, env


def test_one_reference_scores_a_shifted_environment_as_all_failures():
    F, env = two_environments()
    one = EqualWeightClassifier(directions=DIRECTIONS).fit(F)
    assert (one.score(F[env == "sim"]) < 50).all()


def test_per_environment_reference_centres_each_environment_at_50():
    F, env = two_environments()
    model = EnvironmentScore(directions=DIRECTIONS).fit(F, env)
    score = model.score(F, env)
    for name in ("real", "sim"):
        assert abs(np.median(score[env == name]) - 50) < 10
        assert 0.3 < model.predict(F[env == name], env[env == name]).mean() < 0.7
    # within an environment the order is the one of the single-reference score
    one = EqualWeightClassifier(directions=DIRECTIONS).fit(F[env == "sim"])
    assert np.allclose(score[env == "sim"], one.score(F[env == "sim"]))


def test_unknown_environment_falls_back_to_pooled_or_unlabeled_reference():
    F, env = two_environments()
    model = EnvironmentScore(directions=DIRECTIONS).fit(F[env == "real"], env[env == "real"])
    pooled = model.models_[POOLED].score(F[env == "sim"])
    assert np.allclose(model.score(F[env == "sim"], env[env == "sim"]), pooled)
    model.fit_unlabeled(F[env == "sim"], "sim")
    assert abs(np.median(model.score(F[env == "sim"], env[env == "sim"])) - 50) < 10


def test_save_and_load_give_the_same_scores(tmp_path):
    F, env = two_environments()
    model = EnvironmentScore(directions=DIRECTIONS, groups={"g": ("a", "b")}).fit(F, env)
    loaded = EnvironmentScore.load(model.save(tmp_path / "params.json"))
    assert np.allclose(model.score(F, env), loaded.score(F, env))
    assert np.allclose(model.breakdown(F, env), loaded.breakdown(F, env))


@pytest.mark.skipif(not (ROOT / "data_sim").is_dir(), reason="sim data not present")
def test_environment_is_detected_from_the_data():
    from src.data import load_dataset
    assert set(environments(load_dataset(ROOT / "data"))) == {"real"}
    assert set(environments(load_dataset(ROOT / "data_sim"))) == {"sim"}
