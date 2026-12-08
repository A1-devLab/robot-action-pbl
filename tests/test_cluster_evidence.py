import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless((ROOT / "data_sim").is_dir(), "sim data not present")
class ClusterEvidenceTest(unittest.TestCase):
    """The v3 cluster names are claims about raw inputs; check them in both environments."""

    @classmethod
    def setUpClass(cls):
        from experiments.cluster_video_evidence import clusters, evidence_table
        episodes, env, F, _, _, cluster = clusters()
        cls.table = evidence_table(episodes, env, F, cluster).set_index(["environment", "cluster"])

    def test_released_from_higher_up_lowers_the_arm_less(self):
        for env in ("real", "sim"):
            self.assertGreater(self.table.loc[(env, 0), "median_lower_amount"],
                               self.table.loc[(env, 1), "median_lower_amount"])

    def test_hesitant_carry_has_the_least_steady_shoulder_and_lowest_success(self):
        for env in ("real", "sim"):
            part = self.table.loc[env]
            self.assertEqual(part["median_delta_hold_l_sh_r"].idxmax(), 2)   # direction -1: larger = worse
            self.assertEqual(part["success_rate"].idxmin(), 2)


if __name__ == "__main__":
    unittest.main()
