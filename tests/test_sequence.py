import unittest
from pathlib import Path

import numpy as np

from src.data import load_dataset
from src.sequence import CHANNELS, CHANNELS_WITH_THUMB, build_sequences

ROOT = Path(__file__).resolve().parents[1]


class SequenceTest(unittest.TestCase):
    def test_real_shape_and_grip_ratio(self):
        episodes = load_dataset(ROOT / "data")[:5]
        X, meta = build_sequences(episodes, 20)
        self.assertEqual(X.shape, (5, 20, len(CHANNELS)))
        self.assertFalse(np.isnan(X).any())
        self.assertTrue((X[:, :, -1].max(axis=1) > 0.9).all())          # grip reaches the held level
        self.assertEqual(set(meta["environment"]), {"real"})
        X2, _ = build_sequences(episodes, 20, CHANNELS_WITH_THUMB)
        self.assertEqual(X2.shape[2], len(CHANNELS_WITH_THUMB))

    @unittest.skipUnless((ROOT / "data_sim").is_dir(), "sim data not present")
    def test_sim_uses_the_same_layout(self):
        X, meta = build_sequences(load_dataset(ROOT / "data_sim")[:5], 20)
        self.assertEqual(X.shape, (5, 20, len(CHANNELS)))
        self.assertEqual(set(meta["working_side"]), {"r"})
        self.assertTrue((X[:, :, -1].max(axis=1) > 0.9).all())


if __name__ == "__main__":
    unittest.main()
