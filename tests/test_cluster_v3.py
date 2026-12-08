import unittest

import numpy as np
import pandas as pd

from src.cluster_v3 import AXES, NAMES, SharedClusterer


def blobs(centres, n=12, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(np.vstack([np.array(c) + rng.normal(0, 0.15, (n, len(AXES))) for c in centres]), columns=list(AXES))


class SharedClustererTest(unittest.TestCase):
    def test_names_follow_centres_not_order(self):
        # (carry, release): hesitant = lowest carry, then lowest release, then the rest
        centres = [(-1.0, -0.3), (0.3, 1.0), (0.5, -0.6)]
        expected = {0: 2, 1: 0, 2: 1}          # centre index -> cluster number
        for order in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
            Z = blobs([centres[i] for i in order])
            c = SharedClusterer().fit(Z).predict(Z)
            for block, i in enumerate(order):
                self.assertEqual(set(c[block * 12:(block + 1) * 12]), {expected[i]})

    def test_names_and_new_points(self):
        m = SharedClusterer().fit(blobs([(-1.0, -0.3), (0.3, 1.0), (0.5, -0.6)]))
        new = pd.DataFrame([[0.3, 1.0], [0.5, -0.6], [-1.0, -0.3]], columns=list(AXES))
        self.assertEqual(m.predict(new).tolist(), [0, 1, 2])
        self.assertEqual({m.name(k) for k in range(3)}, set(NAMES.values()))


class AxesTest(unittest.TestCase):
    def test_grasp_is_not_used(self):
        self.assertEqual(AXES, ("carry", "release"))
        Z = blobs([(-1.0, -0.3), (0.3, 1.0), (0.5, -0.6)])
        a = SharedClusterer().fit(Z).predict(Z)
        Z2 = Z.assign(grasp=np.random.default_rng(1).normal(size=len(Z)))
        b = SharedClusterer().fit(Z2).predict(Z2)
        self.assertEqual(a.tolist(), b.tolist())


if __name__ == "__main__":
    unittest.main()
