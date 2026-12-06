"""Quality score with inputs that mean the same thing in both environments (v3).

Why: with per-environment references (src.score_env) the score is centred in each
environment, but two of the four v2 inputs point the opposite way in simulation
(delta_hold_l_el_p, thumb_open_02s; experiments/env_normalized_score.py), so the v2 score
separates success/fail inside real episodes (AUC 0.89) and not inside sim ones (0.53). The
v2 inputs were picked from real-robot labels only.

Rule (select_shared_inputs), run on TRAINING rows only:
  1. For every candidate and every environment with both labels, AUC of the raw input
     inside that environment.
  2. Keep a candidate only if it points the same way in every environment
     (all AUC > 0.5, or all < 0.5). Its direction d = +1 if larger goes with success.
  3. Strength = the weakest environment's |AUC - 0.5|; rank by strength.
  4. Take the k strongest, skipping one whose |r| with an already chosen input is >= max_corr
     (r computed on per-environment z-scores, so level differences between environments do
     not count as correlation).
k = 5 by default: on the task-7 mixed CV (experiments/shared_score.py) k = 3 / 4 / 5 gave
per-environment AUC 0.70/0.66, 0.71/0.71, 0.77/0.75 (real/sim). k was picked after seeing
these numbers, so the k = 5 figures are slightly optimistic.
The score formula itself is unchanged: equal-weight mean of clipped z-scores against the
reference of the episode's own environment (src.score_env), 100 * Phi(s / std_s), success if
>= 50.

Candidates (src.features_phase + src.features_release + two release-speed inputs), all
computed after src.preprocess.prepare (working arm -> left, 30 fps grid):
  grasp    pose_grasp_l_sh_r, pose_grasp_l_wr_p, pose_grasp_l_wr_r, speed_at_grasp
  carry    delta_hold_l_sh_r, delta_hold_l_el_p, pauses_hold, rev_elp_hold
  release  lower_amount, pose_release_l_el_p, thumb_open_02s,
           speed_at_release     mean arm speed over open_start +-3 frames
           speed_after_release  mean arm speed over the first 10 frames (0.33 s) of opening
Phase timings (t_*) are left out: they change with operator practice over the recording
order (reports/cluster) and t_retract happens after the object is already released.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import Episode
from .features_phase import ARM, episode_features, velocity
from .features_release import release_features
from .phases import segment, state_series
from .preprocess import prepare
from .score_env import EnvironmentScore

GROUP_OF = {
    "pose_grasp_l_sh_r": "grasp", "pose_grasp_l_wr_p": "grasp", "pose_grasp_l_wr_r": "grasp",
    "speed_at_grasp": "grasp",
    "delta_hold_l_sh_r": "carry", "delta_hold_l_el_p": "carry", "pauses_hold": "carry",
    "rev_elp_hold": "carry",
    "lower_amount": "release", "pose_release_l_el_p": "release", "thumb_open_02s": "release",
    "speed_at_release": "release", "speed_after_release": "release",
}
CANDIDATES = tuple(GROUP_OF)
GROUP_ORDER = ("grasp", "carry", "release", "other")
DEFAULT_PARAMS = Path(__file__).resolve().parents[1] / "reports/score_v3/params.json"


def release_speed(episode: Episode) -> dict[str, float]:
    episode = prepare(episode)
    p = segment(episode)
    speed = np.sqrt(sum(velocity(state_series(episode, j)) ** 2 for j in ARM))
    o = p.open_start
    return {"speed_at_release": float(speed[max(0, o - 3):o + 4].mean()),
            "speed_after_release": float(speed[o:o + 10].mean())}


def candidate_inputs(episode: Episode) -> dict[str, float]:
    """All 13 candidate inputs of one valid episode (raises ValueError if no grasp)."""
    episode = prepare(episode)
    values = {**episode_features(episode), **release_features(episode), **release_speed(episode)}
    return {name: float(values[name]) for name in CANDIDATES}


def _within_env_z(F: pd.DataFrame, env: np.ndarray) -> pd.DataFrame:
    Z = F.copy()
    for name in np.unique(env):
        part = F[env == name]
        Z[env == name] = (part - part.mean()) / part.std(ddof=0).replace(0.0, 1.0)
    return Z


def select_shared_inputs(F: pd.DataFrame, y, env, k: int = 4, max_corr: float = 0.9) -> dict[str, float]:
    """Directions of the k inputs that point the same way in every labelled environment."""
    y, env = np.asarray(y), np.asarray(env)
    names = [n for n in np.unique(env) if len(np.unique(y[env == n])) == 2]
    if not names:
        raise ValueError("Selection needs both labels in at least one environment")
    rows = {}
    for column in F.columns:
        aucs = []
        for name in names:
            m = env == name
            if F[column][m].std(ddof=0) == 0:
                break
            aucs.append(roc_auc_score(y[m], F[column][m]))
        else:
            side = np.sign(np.array(aucs) - 0.5)
            if np.all(side == side[0]) and side[0] != 0:
                rows[column] = (float(np.min(np.abs(np.array(aucs) - 0.5))), float(side[0]))
    ranked = sorted(rows, key=lambda c: rows[c][0], reverse=True)
    corr = _within_env_z(F[ranked], env).corr().abs() if ranked else None
    chosen: list[str] = []
    for column in ranked:
        if all(corr.loc[column, other] < max_corr for other in chosen):
            chosen.append(column)
        if len(chosen) == k:
            break
    return {c: rows[c][1] for c in chosen}


class SharedScore:
    """select_shared_inputs + per-environment reference (EnvironmentScore)."""

    def __init__(self, k: int = 5, max_corr: float = 0.9):
        self.k, self.max_corr = k, max_corr

    def fit(self, F: pd.DataFrame, y, env) -> "SharedScore":
        env = np.asarray(env)
        self.directions_ = select_shared_inputs(F, y, env, self.k, self.max_corr)
        groups: dict[str, list[str]] = {g: [] for g in GROUP_ORDER}
        for c in self.directions_:
            groups[GROUP_OF.get(c, "other")].append(c)
        groups = {g: c for g, c in groups.items() if c}
        self.model_ = EnvironmentScore(directions=self.directions_,
                                       groups={g: tuple(c) for g, c in groups.items()}).fit(F, env)
        return self

    def score(self, F: pd.DataFrame, env) -> pd.Series:
        return self.model_.score(F, env)

    def predict(self, F: pd.DataFrame, env) -> np.ndarray:
        return self.model_.predict(F, env)

    def breakdown(self, F: pd.DataFrame, env) -> pd.DataFrame:
        return self.model_.breakdown(F, env)

    def group_z(self, F: pd.DataFrame, env) -> pd.DataFrame:
        return self.model_.group_z(F, env)

    def fit_unlabeled(self, F: pd.DataFrame, name: str) -> "SharedScore":
        self.model_.fit_unlabeled(F, name)
        return self


def load(path: str | Path = DEFAULT_PARAMS) -> EnvironmentScore:
    """The demo model: inputs, directions and per-environment reference statistics fitted on
    all labelled real + sim episodes (experiments/score_v3_report.py writes the file)."""
    return EnvironmentScore.load(path)
