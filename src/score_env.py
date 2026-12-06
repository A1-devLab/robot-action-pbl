"""Environment-normalized quality score: one reference per environment.

Problem (tasks 7/8, reports/domain_evaluation): the v2 score turns each input into a z-score
with ONE reference mean/std. Real-robot and simulation episodes differ in level (different
object, robot model, frame rate), so with a real reference every sim episode scored below 50
and was predicted as a failure, and pooled clusters split by environment instead of quality.

Fix: detect the environment of each episode from the data (src.preprocess.environment, frame
rate: real 30 fps / sim about 9.4 fps; the column format does not tell, demo CSVs all use the
sim format) and standardize the inputs against the reference statistics of THAT environment:

    z_i   = d_i * (x_i - mean_i[env]) / std_i[env], clipped to [-3, 3]
    s     = mean of z_i                              (equal weights, same as v2)
    score = 100 * Phi(s / std_s[env])                success if score >= 50

So 50 always means "average episode of its own environment" and the score measures quality
relative to episodes recorded under the same conditions. Directions, inputs and threshold are
the v2 ones; only the reference statistics are split. Labels are not used in fit().

An environment that has no reference rows can be given reference rows without labels
(fit_unlabeled) - e.g. the unlabeled episodes of a new environment - otherwise it falls back
to the pooled reference of all environments.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .classify import DEFAULT_THRESHOLD, EqualWeightClassifier, predict_from_score
from .data import Episode
from .preprocess import environment

POOLED = "pooled"


def environments(episodes: list[Episode]) -> np.ndarray:
    return np.array([environment(e) for e in episodes])


@dataclass
class EnvironmentScore:
    directions: dict[str, float]
    groups: dict[str, tuple[str, ...]] | None = None
    threshold: float = DEFAULT_THRESHOLD
    models_: dict[str, EqualWeightClassifier] = field(default_factory=dict)

    def _new(self) -> EqualWeightClassifier:
        return EqualWeightClassifier(directions=dict(self.directions), threshold=self.threshold,
                                     groups=dict(self.groups) if self.groups else None)

    def fit(self, F: pd.DataFrame, env) -> "EnvironmentScore":
        """Reference statistics per environment (and pooled as a fallback). Labels unused."""
        env = np.asarray(env)
        self.models_ = {POOLED: self._new().fit(F)}
        for name in np.unique(env):
            self.models_[str(name)] = self._new().fit(F[env == name])
        return self

    def fit_unlabeled(self, F: pd.DataFrame, name: str) -> "EnvironmentScore":
        """Add or replace the reference of one environment from unlabeled feature rows."""
        self.models_[name] = self._new().fit(F)
        return self

    def _apply(self, F: pd.DataFrame, env, method: str) -> pd.DataFrame | pd.Series:
        env = np.asarray(env)
        parts = []
        for name in np.unique(env):
            model = self.models_.get(str(name), self.models_[POOLED])
            parts.append(getattr(model, method)(F[env == name]))
        return pd.concat(parts).loc[F.index]

    def score(self, F: pd.DataFrame, env) -> pd.Series:
        return self._apply(F, env, "score")

    def predict(self, F: pd.DataFrame, env) -> np.ndarray:
        return predict_from_score(self.score(F, env), self.threshold)

    def group_z(self, F: pd.DataFrame, env) -> pd.DataFrame:
        return self._apply(F, env, "group_z")

    def breakdown(self, F: pd.DataFrame, env) -> pd.DataFrame:
        return self._apply(F, env, "breakdown")

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {name: {"directions": m.directions_, "mean": m.mean_.to_dict(), "std": m.std_.to_dict(),
                          "std_s": m.std_s_, "threshold": m.threshold,
                          "groups": {g: list(c) for g, c in (m.groups or {}).items()}}
                   for name, m in self.models_.items()}
        path.write_text(json.dumps({"environments": payload}, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "EnvironmentScore":
        data = json.loads(Path(path).read_text(encoding="utf-8"))["environments"]
        first = data[POOLED]
        groups = {g: tuple(c) for g, c in first["groups"].items()} or None
        out = cls(directions=first["directions"], threshold=first["threshold"], groups=groups)
        for name, payload in data.items():
            model = out._new()
            model.directions_ = dict(payload["directions"])
            model.mean_, model.std_ = pd.Series(payload["mean"]), pd.Series(payload["std"])
            model.std_s_ = payload["std_s"]
            out.models_[name] = model
        return out
