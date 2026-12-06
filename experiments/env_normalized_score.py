"""Before/after comparison of environment normalization for the v2 score (todo item 1).

Before = v2 score with ONE reference (the training rows, pooled over environments)
         -> the setup of experiments/domain_evaluation.py ('v2_score', 'score_no_thumb').
After  = src.score_env.EnvironmentScore: one reference per environment, environment detected
         from the frame rate (src.preprocess.environment), not from labels or file names.

Scenarios and folds are the ones of experiments/domain_evaluation.py (make_splits, seeds
42 43 44), so the 'before' rows reproduce its task-7 numbers.
- mixed_cv     5-fold CV over real + sim, stratified by environment x label
- real_to_sim  reference fitted on real only. 'after' also needs a sim reference; it is
- sim_to_real  taken from the UNLABELED target episodes (their four inputs only, no labels):
               the transductive case of a new environment whose labels are unknown.
Labels are used only to measure; no step of either method fits on labels.

Extra columns: pred_success_<env> = share of episodes predicted as success per environment
(the "all sim predicted as failure" symptom), true rate for comparison in the header.

Outputs: reports/env_normalized/summary.csv (not committed)
Run from the repo root: python -m experiments.env_normalized_score
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.domain_evaluation import (DIRECTIONS, GROUPS, SAFE_DIRECTIONS, SAFE_GROUPS,
                                           make_splits, metrics)
from src.classify import EqualWeightClassifier
from src.data import load_dataset
from src.score_env import EnvironmentScore, environments
from src.score_v2 import score_inputs_v2

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44)
VARIANTS = {"v2": (DIRECTIONS, GROUPS), "no_thumb": (SAFE_DIRECTIONS, SAFE_GROUPS)}


def scores_before(F, train, test, directions, groups, *_):
    model = EqualWeightClassifier(directions=dict(directions), groups=dict(groups)).fit(F.iloc[train])
    return model.score(F.iloc[test]).to_numpy()


def scores_after(F, train, test, directions, groups, env):
    model = EnvironmentScore(directions=dict(directions), groups=dict(groups)).fit(F.iloc[train], env[train])
    for name in np.unique(env[test]):
        if name not in env[train]:        # new environment: reference from its unlabeled inputs
            model.fit_unlabeled(F.iloc[test][env[test] == name], str(name))
    return model.score(F.iloc[test], env[test]).to_numpy()


def evaluate(F, y, env):
    rows = []
    for seed in SEEDS:
        for scenario, folds in make_splits(env, y, seed).items():
            for variant, (directions, groups) in VARIANTS.items():
                for method, scorer in (("before (one reference)", scores_before),
                                       ("after (per-environment)", scores_after)):
                    s = np.full(len(y), np.nan)
                    for train, test in folds:
                        s[test] = scorer(F, train, test, directions, groups, env)
                    done = np.isfinite(s)
                    row = dict(seed=seed, scenario=scenario, variant=variant, method=method,
                               **{k: v for k, v in metrics(y[done], s[done] / 100).items()
                                  if k in ("accuracy", "balanced_accuracy", "auc")})
                    for name in ("real", "sim"):
                        m = done & (env == name)
                        if m.any():
                            row[f"pred_success_{name}"] = float((s[m] >= 50).mean())
                            row[f"acc_{name}"] = float(((s[m] >= 50) == y[m]).mean())
                    rows.append(row)
    return pd.DataFrame(rows)


def main():
    real, sim = load_dataset(ROOT / "data"), load_dataset(ROOT / "data_sim")
    episodes = real + sim
    env = environments(episodes)
    truth = np.array(["real"] * len(real) + ["sim"] * len(sim))
    print(f"environment detection: {int((env == truth).sum())}/{len(env)} correct")
    y = np.array([e.label for e in episodes])
    F = pd.DataFrame([score_inputs_v2(e) for e in episodes])
    print("true success rate: " + ", ".join(f"{n} {y[env == n].mean():.2f}" for n in ("real", "sim")) + "\n")

    raw = evaluate(F, y, env)
    columns = ["accuracy", "balanced_accuracy", "auc", "acc_real", "acc_sim", "pred_success_real", "pred_success_sim"]
    summary = raw.groupby(["scenario", "variant", "method"], sort=False)[columns].mean().round(3)
    out = ROOT / "reports/env_normalized"
    out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out / "per_seed.csv", index=False)
    summary.to_csv(out / "summary.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.to_string())
    print(f"\nOutputs: {out}")


if __name__ == "__main__":
    main()
