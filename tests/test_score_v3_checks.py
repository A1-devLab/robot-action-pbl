import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from experiments.score_v3_checks import auc, env_auc, oof, select, shuffled
from src.score_shared import SharedScore, select_shared_inputs


def toy(seed=0, n=40):
    """Two environments at different levels: 'good' and 'low' point the same way in both,
    'flip' the opposite way, 'count' is a tied integer input, 'noise' carries nothing."""
    rng = np.random.default_rng(seed)
    env = np.array(["real"] * n + ["sim"] * n)
    y = np.tile([0, 1], n)
    F = pd.DataFrame({
        "good": y + rng.normal(0, 0.7, 2 * n),
        "flip": np.where(env == "real", 1, -1) * y + rng.normal(0, 0.5, 2 * n),
        "low": -y + rng.normal(0, 0.9, 2 * n),
        "count": (rng.integers(0, 4, 2 * n) + y).astype(float),
        "noise": rng.normal(size=2 * n),
    })
    F.loc[env == "sim"] += 5.0
    return F, y, env


def folds_of(y, env, seed=0):
    strata = np.array([f"{e}_{v}" for e, v in zip(env, y)])
    return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), strata))


class ScoreV3ChecksTests(unittest.TestCase):
    def test_auc_is_sklearn_auc_also_with_ties(self):
        rng = np.random.default_rng(1)
        y = np.tile([0, 1], 15)
        for x in (rng.normal(size=30), rng.integers(0, 3, 30).astype(float)):
            self.assertAlmostEqual(auc(y, x), roc_auc_score(y, x), places=12)

    def test_selection_and_scores_equal_the_team_classes(self):
        F, y, env = toy()
        X = F.to_numpy(dtype=float)
        for k in (2, 3, 5):
            columns, directions, _ = select(X, y, env, k)
            expected = select_shared_inputs(F, y, env, k)
            self.assertEqual([F.columns[j] for j in columns], list(expected))
            self.assertEqual(directions, list(expected.values()))
        self.assertNotIn("flip", [F.columns[j] for j in select(X, y, env, 5)[0]])
        folds = folds_of(y, env)
        team = np.full(len(y), np.nan)
        for train, test in folds:
            model = SharedScore(k=3).fit(F.iloc[train], y[train], env[train])
            team[test] = model.score(F.iloc[test], env[test]).to_numpy()
        np.testing.assert_allclose(oof(X, y, env, folds, k=3), team, rtol=0, atol=1e-9)

    def test_other_variants_give_finite_scores_and_rank_the_toy_labels(self):
        F, y, env = toy()
        X, folds = F.to_numpy(dtype=float), folds_of(y, env)
        for kw in (dict(kind="per_environment", k=2), dict(kind="logistic", C=1.0),
                   dict(k=3, weighted=True), dict(k=3, rank="mean")):
            s = oof(X, y, env, folds, **kw)
            self.assertTrue(np.isfinite(s).all() and (s >= 0).all() and (s <= 100).all())
            self.assertTrue(all(value > 0.7 for value in env_auc(s, y, env).values()), kw)

    def test_shuffle_stays_inside_groups(self):
        y = np.array([0, 0, 1, 1, 1, 0, 1, 0, 0, 1])
        groups = np.array([-1, -1, -1, 0, 0, 0, 0, 1, 1, 1])
        rng = np.random.default_rng(0)
        for _ in range(20):
            out = shuffled(y, groups, rng)
            np.testing.assert_array_equal(out[groups == -1], y[groups == -1])
            for g in (0, 1):
                self.assertEqual(out[groups == g].sum(), y[groups == g].sum())
        np.testing.assert_array_equal(y, [0, 0, 1, 1, 1, 0, 1, 0, 0, 1])     # input not modified

    def test_fold_without_a_shared_input_scores_50(self):
        F, y, env = toy()
        X = F[["flip"]].to_numpy(dtype=float)       # the only input points opposite ways
        s = oof(X, y, env, folds_of(y, env))
        np.testing.assert_array_equal(s, np.full(len(y), 50.0))


if __name__ == "__main__":
    unittest.main()
