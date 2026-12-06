"""Task 3 (v3): cluster episodes of BOTH environments by grasp, carry and release.

Input  : the three v3 sub-scores as mean oriented z (src.score_shared, group_z), each
         z-scored against the reference of the episode's own environment
         (0 = average episode of that environment, larger = better). Labels are never used.
Model  : KMeans(k=3, n_init=50, random_state=0) on (grasp, carry, release).
Names  : assigned from the cluster centres, not from labels, so new data gets the same names
           - lowest carry                 -> 2 "hesitant carry"
           - of the rest, lowest grasp    -> 1 "atypical grasp posture"
           - remaining                    -> 0 "steady carry and placement"
         carry   = delta_hold_l_sh_r (-) and rev_elp_hold (-): the shoulder turns in and the
                   elbow changes direction while holding -> the arm hesitates
         grasp   = pose_grasp_l_wr_r (+): wrist roll when the hand closes
         release = pose_release_l_el_p (+), lower_amount (+): how far the arm came down
Why not cluster_v2: v2 axes are z-scored against ONE reference, so pooled clusters split by
environment (42 of 43 sim episodes in one cluster, ARI with environment 0.69,
reports/domain_evaluation). Here every axis is centred per environment, so the clusters
describe how an episode differs from its own environment's average; the environment
itself is removed by construction, not discovered by the clustering.
Evidence (reports/score_v3/README.md): cluster 0 has the highest success rate in both
environments, clusters 1 and 2 the lowest; the names come from the input meanings and the
sim videos were not used to name them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

AXES = ("grasp", "carry", "release")
NAMES = {
    0: "steady carry and placement",
    1: "atypical grasp posture",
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
        grasp = int(rest["grasp"].idxmin())
        steady = int(rest.drop(index=grasp).index[0])
        self.relabel_ = {steady: 0, grasp: 1, hesitant: 2}
        self.centres_ = centres.rename(index=self.relabel_).sort_index()
        return self

    def predict(self, Z: pd.DataFrame) -> np.ndarray:
        raw = self.kmeans_.predict(Z[list(AXES)].to_numpy(dtype=float))
        return np.array([self.relabel_[int(c)] for c in raw])

    @staticmethod
    def name(cluster: int) -> str:
        return NAMES[int(cluster)]
