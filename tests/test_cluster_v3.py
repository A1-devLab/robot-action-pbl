import unittest

import numpy as np
import pandas as pd

from src.cluster_v3 import AXES, NAMES, SharedClusterer


def blobs(centres, n=12, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(np.vstack([np.array(c) + rng.normal(0, 0.15, (n, 3)) for c in centres]), columns=list(AXES))


class SharedClustererTest(unittest.TestCase):
    def test_names_follow_centres_not_order(self):
        # (grasp, carry, release): hesitant = lowest carry, then lowest grasp, then the rest
        centres = [(0.6, -1.0, -0.3), (0.3, 0.6, 0.2), (-1.5, 0.0, 0.1)]
        expected = {0: 2, 1: 0, 2: 1}          # centre index -> cluster number
        for order in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
            Z = blobs([centres[i] for i in order])
            c = SharedClusterer().fit(Z).predict(Z)
            for block, i in enumerate(order):
                self.assertEqual(set(c[block * 12:(block + 1) * 12]), {expected[i]})

    def test_names_and_new_points(self):
        m = SharedClusterer().fit(blobs([(0.6, -1.0, -0.3), (0.3, 0.6, 0.2), (-1.5, 0.0, 0.1)]))
        new = pd.DataFrame([[0.3, 0.6, 0.2], [-1.5, 0.0, 0.1], [0.6, -1.0, -0.3]], columns=list(AXES))
        self.assertEqual(m.predict(new).tolist(), [0, 1, 2])
        self.assertEqual({m.name(k) for k in range(3)}, set(NAMES.values()))


if __name__ == "__main__":
    unittest.main()
