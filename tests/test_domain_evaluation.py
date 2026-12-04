"""Regression checks for holdout separation and matched cluster coordinates."""
import unittest
import numpy as np
import pandas as pd
from experiments.domain_evaluation import make_splits, fit_cluster


class DomainEvaluationTests(unittest.TestCase):
    def test_heldout_domains_and_exact_oof_coverage(self):
        domains = np.array(['real']*48+['sim']*43)
        y = np.array([0]*21+[1]*27+[0]*26+[1]*17)
        for seed in (42, 43, 44):
            splits = make_splits(domains, y, seed)
            for name, folds in splits.items():
                for train, test in folds:
                    self.assertFalse(set(train) & set(test))
                    if name != 'mixed_cv':
                        self.assertFalse(set(domains[train]) & set(domains[test]))
                if name == 'mixed_cv':
                    np.testing.assert_array_equal(np.sort(np.concatenate([b for a, b in folds])), np.arange(91))

    def test_cluster_and_score_share_training_coordinates(self):
        rng = np.random.default_rng(12)
        F = pd.DataFrame(rng.normal(size=(30, 4)), columns=[
            'delta_hold_l_sh_r', 'delta_hold_l_el_p', 'rev_elp_hold', 'thumb_open_02s'])
        for safe in (False, True):
            score, km = fit_cluster(F, safe)
            expected = F[list(score.directions_)].mean()
            pd.testing.assert_series_equal(score.mean_, expected)
            source_z = score.group_z(F)
            np.testing.assert_array_equal(km.predict(source_z), km.labels_)
            for c in range(3):
                np.testing.assert_allclose(km.cluster_centers_[c], source_z[km.labels_ == c].mean(), atol=1e-12)
            before = km.cluster_centers_.copy()
            km.predict(score.group_z(F+100))
            np.testing.assert_array_equal(km.cluster_centers_, before)


if __name__ == '__main__':
    unittest.main()
