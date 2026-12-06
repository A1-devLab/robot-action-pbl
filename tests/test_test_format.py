"""Demo-day CSV format (12/4 notice): real and sim episodes both arrive with 2nd-dataset
column names. Each must be told apart from its data, and thumb columns that arrive in each
other's place must be put back, so that results equal those on the original files."""

import csv
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.make_test_format import SIM_COLUMNS, convert_file, real_to_sim
from src import score_shared, score_v2
from src.data import MOTION_COLUMNS, load_folder
from src.demo import pipeline_v2, pipeline_v3, run, summarize
from src.preprocess import environment_votes, prepare, thumb_roles_swapped

ROOT = Path(__file__).resolve().parents[1]
REAL = sorted((ROOT / "data").glob("*/episode_*.csv"))
SIM = sorted((ROOT / "data_sim").glob("*/episode_*.csv"))


def motion(episode):
    return np.array([[row[c] for c in MOTION_COLUMNS] for row in episode.frames])


@unittest.skipUnless(REAL, "real dataset not present")
class TestFormatTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.real = REAL[:2] + REAL[-2:]      # two fail, two success
        self.sim = SIM[:2] + SIM[-2:]

    def copy(self, paths, name):
        folder = self.root / name
        folder.mkdir()
        for path in paths:
            shutil.copy(path, folder / path.name)
        return {e.episode_id: e for e in load_folder(folder)}

    def convert(self, paths, thumb, name):
        for path in paths:
            convert_file(path, self.root / name / path.name, real_to_sim(thumb))
        return {e.episode_id: e for e in load_folder(self.root / name)}

    def test_real_in_test_format_is_real_and_unchanged(self):
        original = self.copy(self.real, "original")
        for thumb in ("semantic", "swapped"):
            for key, episode in self.convert(self.real, thumb, thumb).items():
                self.assertEqual(episode.summary["issues"], "")
                p, q = prepare(episode), prepare(original[key])
                self.assertEqual(p.summary["environment"], "real")
                self.assertEqual(p.summary["thumb_swapped"], thumb == "swapped")
                self.assertFalse(q.summary["thumb_swapped"])
                np.testing.assert_array_equal(motion(p), motion(q))

    @unittest.skipUnless(SIM, "sim dataset not present")
    def test_sim_with_swapped_thumbs_is_put_back(self):
        original = self.copy(self.sim, "original")
        for key, episode in self.convert(self.sim, "swapped", "swapped").items():
            p, q = prepare(episode), prepare(original[key])
            self.assertEqual((p.summary["environment"], p.summary["thumb_swapped"]), ("sim", True))
            self.assertEqual((q.summary["environment"], q.summary["thumb_swapped"]), ("sim", False))
            np.testing.assert_array_equal(motion(p), motion(q))

    def test_one_changed_cue_does_not_flip_the_environment(self):
        episode = next(iter(self.copy(self.real[:1], "one").values()))
        self.assertEqual(set(environment_votes(episode).values()), {"real"})
        slow = replace(episode, frames=episode.frames[::3])     # 10 fps, like the simulator
        self.assertEqual(environment_votes(slow)["frame_rate"], "sim")
        self.assertEqual(prepare(slow).summary["environment"], "real")
        if SIM:
            sim = next(iter(self.copy(SIM[:1], "sim").values()))
            self.assertEqual(set(environment_votes(sim).values()), {"sim"})

    def test_thumb_check_needs_a_grasp(self):
        episode = next(iter(self.copy(self.real[:1], "one").values()))
        flat = replace(episode, frames=[{c: (0.0 if c.startswith("action.") else v) for c, v in row.items()}
                                        for row in episode.frames])
        self.assertFalse(thumb_roles_swapped(flat, "l"))
        self.assertFalse(thumb_roles_swapped(episode, "l"))

    def test_demo_on_a_mixed_test_format_folder(self):
        mixed = self.root / "mixed"
        for path in self.real:
            convert_file(path, mixed / f"semantic_{path.name}", real_to_sim("semantic"))
            convert_file(path, mixed / f"swapped_{path.name}", real_to_sim("swapped"))
        for path in self.sim:
            convert_file(path, mixed / f"sim_{path.name}", real_to_sim("swapped"))
        original = list(self.copy(self.real, "original").values())
        # v2 reads the thumb (thumb_open_02s), v3 is the demo default
        for pipeline in (pipeline_v2(score_v2.load(), None), pipeline_v3(score_shared.load(), None)):
            base = run(original, pipeline).set_index("episode_id")
            table = run(load_folder(mixed), pipeline).set_index("episode_id")
            self.assertTrue((table["status"] == "ok").all())
            for path in self.real:
                for prefix in ("semantic_", "swapped_"):
                    row = table.loc[prefix + path.stem]
                    self.assertEqual((row["environment"], row["thumb_swapped"]), ("real", prefix == "swapped_"))
                    self.assertAlmostEqual(row["score"], base.loc[path.stem, "score"], places=9)
            for path in self.sim:
                row = table.loc["sim_" + path.stem]
                self.assertEqual((row["environment"], row["thumb_swapped"]), ("sim", True))
                self.assertEqual(row["environment_votes"], "frame_rate=sim, finger_state=sim, working_hand=sim")
        if self.sim:
            self.assertIn("environment: ", summarize(table.reset_index()))

    @unittest.skipUnless(SIM, "sim dataset not present")
    def test_column_order_is_the_2nd_dataset(self):
        with SIM[0].open(encoding="utf-8-sig", newline="") as stream:
            self.assertEqual(tuple(next(csv.reader(stream))), SIM_COLUMNS)


if __name__ == "__main__":
    unittest.main()
