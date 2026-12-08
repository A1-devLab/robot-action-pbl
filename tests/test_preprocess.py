import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.data import load_dataset
from src.phases import segment
from src.preprocess import (ARM_JOINTS, MIRRORED, environment, grip, prepare, resample,
                            seconds, to_working_frame, working_side)

ROOT = Path(__file__).resolve().parents[1]


def mirror_to_right(episode):
    """Make a fake right-arm episode: swap sides and flip roll/yaw, like the simulation."""
    frames = []
    for row in episode.frames:
        new = dict(row)
        for column, value in row.items():
            for side, other in (("l", "r"), ("r", "l")):
                prefix = f".{side}_"
                if prefix in column:
                    joint = column.split(prefix, 1)[1]
                    sign = -1.0 if joint in MIRRORED else 1.0
                    new[column.replace(prefix, f".{other}_")] = sign * value
        frames.append(new)
    return replace(episode, frames=frames)


class PreprocessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real = load_dataset(ROOT / "data")

    def column(self, episode, name):
        return np.array([row[name] for row in episode.frames])

    def test_real_episode_keeps_left_arm(self):
        e = self.real[0]
        out = to_working_frame(e)
        self.assertEqual(out.summary["working_side"], "l")
        for j in ARM_JOINTS:
            np.testing.assert_allclose(self.column(out, f"state.l_{j}"), self.column(e, f"state.l_{j}"))
        self.assertAlmostEqual(np.percentile(grip(out, "l"), 90), 1.0)
        self.assertAlmostEqual(out.summary["fps"], 30.0, delta=0.5)

    def test_mirrored_episode_is_brought_back(self):
        e = self.real[0]
        fake = mirror_to_right(e)
        self.assertEqual(working_side(fake), "r")
        back = to_working_frame(fake, grip_ratio=False)
        self.assertEqual(back.summary["working_side"], "r")
        for kind in ("state", "action"):
            for j in ARM_JOINTS:
                np.testing.assert_allclose(self.column(back, f"{kind}.l_{j}"),
                                           self.column(e, f"{kind}.l_{j}"))
        np.testing.assert_allclose(grip(back, "l"), grip(e, "l"))

    def test_environment_does_not_depend_on_the_working_arm(self):
        """Notice: test data may use either arm in either environment."""
        for e in self.real[:5]:
            right = mirror_to_right(e)
            self.assertEqual(environment(right), "real")
            slow_right = resample(right, 9.4)          # right arm and simulator frame rate
            self.assertEqual(environment(slow_right), "real")
            self.assertEqual(prepare(slow_right).summary["environment"], "real")

    @unittest.skipUnless((ROOT / "data_sim").is_dir(), "sim dataset not present")
    def test_sim_with_the_left_arm_stays_sim(self):
        for e in load_dataset(ROOT / "data_sim")[:5]:
            left = mirror_to_right(e)                  # sim right arm -> left arm
            self.assertEqual(working_side(left), "l")
            self.assertEqual(environment(left), "sim")

    def test_input_is_not_modified_and_time_is_seconds(self):
        e = self.real[0]
        before = dict(e.frames[10])
        to_working_frame(mirror_to_right(e))
        to_working_frame(e)
        self.assertEqual(e.frames[10], before)
        t = seconds(e)
        self.assertEqual(t[0], 0.0)
        self.assertAlmostEqual(t[30], 1.0, delta=0.05)

    @unittest.skipUnless((ROOT / "data_sim").is_dir(), "sim data not present")
    def test_both_datasets_end_up_left_with_grip_0_to_1(self):
        sim = load_dataset(ROOT / "data_sim")
        self.assertEqual({working_side(e) for e in self.real}, {"l"})
        self.assertEqual({working_side(e) for e in sim}, {"r"})
        self.assertEqual({environment(e) for e in self.real}, {"real"})
        self.assertEqual({environment(e) for e in sim}, {"sim"})
        for e in self.real + sim:
            g = grip(to_working_frame(e), "l")
            self.assertAlmostEqual(np.percentile(g, 90), 1.0)
            self.assertLess(g.min(), 0.2)   # the hand is open at some point

    def test_prepare_keeps_real_episodes_and_is_idempotent(self):
        e = self.real[0]
        p = prepare(e)
        self.assertEqual(len(p.frames), len(e.frames))
        self.assertEqual(p.frames[50]["state.l_el_p"], e.frames[50]["state.l_el_p"])
        self.assertEqual(p.frames[50]["state.l_hand_index"], e.frames[50]["state.l_hand_index"])
        self.assertIs(prepare(p), p)

    @unittest.skipUnless((ROOT / "data_sim").is_dir(), "sim data not present")
    def test_sim_is_resampled_to_30fps_and_segments(self):
        for e in load_dataset(ROOT / "data_sim"):
            p = prepare(e)
            t = seconds(p)
            np.testing.assert_allclose(np.diff(t), 1 / 30, atol=1e-6)
            self.assertAlmostEqual(t[-1], seconds(e)[-1], delta=1 / 30)
            self.assertEqual(p.summary["environment"], "sim")
            ph = segment(p)
            self.assertLess(ph.close_start, ph.close_end)
            self.assertLessEqual(ph.open_start, ph.open_end)


if __name__ == "__main__":
    unittest.main()
