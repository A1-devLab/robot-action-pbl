"""Task 3 (v3): cluster episodes of BOTH environments by how the object is carried and released.

Input  : two of the three v3 sub-scores (src.score_shared, group_z): carry and release, each
         the mean oriented z against the reference of the episode's own environment
         (0 = average episode of that environment, larger = better). Labels are never used.
         carry   = delta_hold_l_sh_r (-) and rev_elp_hold (-): the shoulder turns in and the
                   elbow changes direction while holding -> the arm hesitates
         release = pose_release_l_el_p (+), lower_amount (+): how far the arm came down
                   before the hand opened -> low = released from higher up
Model  : KMeans(k=3, n_init=50, random_state=0) on (carry, release).
Names  : assigned from the cluster centres, not from labels, so new data gets the same names
           - lowest carry                   -> 2 "hesitant carry"
           - of the rest, lowest release    -> 1 "steady carry, released from higher up"
           - remaining                      -> 0 "steady carry, lowered before release"
Why two axes (12/8, team decision after experiments/score_v3_checks.py): the grasp axis is
a single input (pose_grasp_l_wr_r). With (grasp, carry, release) the bootstrap ARI was 0.50
(5th pct 0.25) and the silhouette 0.26; with (carry, release) 0.84 (0.56) and 0.40, and the
success-rate order of the clusters is the same in both environments. The release axis also
matches both failure definitions (real: bottle tips over; sim: object rotates or tilts after
release) and the "dropped from high" example of the project description.
Why not cluster_v2: v2 axes are z-scored against ONE reference, so pooled clusters split by
environment (42 of 43 sim episodes in one cluster, ARI with environment 0.69,
reports/domain_evaluation). Here every axis is centred per environment, so the clusters
describe how an episode differs from its own environment's average; the environment
itself is removed by construction, not discovered by the clustering.
Evidence: reports/score_v3/README.md (centres, sizes, success rate per environment) and
experiments/cluster_video_evidence.py (frames of the episodes closest to each centre).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

AXES = ("carry", "release")
NAMES = {
    0: "steady carry, lowered before release",
    1: "steady carry, released from higher up",
    2: "hesitant carry",
}


@dataclass
class SharedClusterer:
    seed: int = 0

    def fit(self, Z: pd.DataFrame) -> "SharedClusterer":
        X = Z[list(AXES)].to_numpy(dtype=float)
        self.kmeans_ = KMeans(3, n_init=50, random_state=self.seed).fit(X)
        centres = pd.DataFrame(self.kmeans_.cluster_centers_, columns=list(AXES))
        hesitant = int(centres["carry"].idxmin())
        rest = centres.drop(index=hesitant)
        high = int(rest["release"].idxmin())
        steady = int(rest.drop(index=high).index[0])
        self.relabel_ = {steady: 0, high: 1, hesitant: 2}
        self.centres_ = centres.rename(index=self.relabel_).sort_index()
        return self

    def predict(self, Z: pd.DataFrame) -> np.ndarray:
        raw = self.kmeans_.predict(Z[list(AXES)].to_numpy(dtype=float))
        return np.array([self.relabel_[int(c)] for c in raw])

    @staticmethod
    def name(cluster: int) -> str:
        return NAMES[int(cluster)]
