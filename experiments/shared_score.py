"""v3 score (inputs shared by both environments) vs v2, on the task-7 splits.

Methods (all score 0-100, success if >= 50, no label-tuned threshold):
  v2, one reference        the v2 score as evaluated in experiments/domain_evaluation.py
  v2, per-environment      src.score_env (todo item 1)
  v3, shared inputs        src.score_shared: inputs chosen INSIDE each training fold so that
                           they point the same way in both environments, per-env reference
Splits: experiments/domain_evaluation.make_splits, seeds 42 43 44. In real_to_sim and
sim_to_real only one environment has labels, so v3 selects on that one; the target
environment's reference comes from its unlabeled inputs (as in env_normalized_score.py).

Main columns: auc_real / auc_sim = AUC inside each environment (out-of-fold scores). Pooled
AUC mixes in the environment base rates (real 56% success, sim 40%), so the per-environment
AUCs are the fair measure of "does the score rank quality".

Also printed: how often each input was chosen over the mixed-CV folds (stability), and the
inputs chosen on all 91 episodes (the demo model) with their in-sample AUC per environment.
Outputs: reports/shared_score/ (not committed). Run: python -m experiments.shared_score
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.domain_evaluation import DIRECTIONS, GROUPS, make_splits, metrics
from src.classify import EqualWeightClassifier
from src.data import load_dataset
from src.score_env import EnvironmentScore, environments
from src.score_shared import CANDIDATES, SharedScore, candidate_inputs

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44)
V2 = list(DIRECTIONS)


def v2_one(F, y, env, train, test):
    m = EqualWeightClassifier(directions=dict(DIRECTIONS), groups=dict(GROUPS)).fit(F[V2].iloc[train])
    return m.score(F[V2].iloc[test]).to_numpy(), None


def _add_unlabeled(model, F, env, train, test):
    for name in np.unique(env[test]):
        if name not in env[train]:
            model.fit_unlabeled(F.iloc[test][env[test] == name], str(name))


def v2_env(F, y, env, train, test):
    m = EnvironmentScore(directions=dict(DIRECTIONS), groups=dict(GROUPS)).fit(F[V2].iloc[train], env[train])
    _add_unlabeled(m, F[V2], env, train, test)
    return m.score(F[V2].iloc[test], env[test]).to_numpy(), None


def v3_shared(k):
    def run(F, y, env, train, test):
        m = SharedScore(k=k).fit(F.iloc[train], y[train], env[train])
        cols = list(m.directions_)
        _add_unlabeled(m, F, env, train, test)
        return m.score(F.iloc[test], env[test]).to_numpy(), cols
    return run


METHODS = {"v2, one reference": v2_one, "v2, per-environment": v2_env,
           "v3, shared inputs (k=3)": v3_shared(3), "v3, shared inputs (k=4)": v3_shared(4),
           "v3, shared inputs (k=5)": v3_shared(5)}


def env_auc(y, s, env, name):
    m = (env == name) & np.isfinite(s)
    return roc_auc_score(y[m], s[m]) if m.any() and len(np.unique(y[m])) == 2 else np.nan


def main():
    episodes = load_dataset(ROOT / "data") + load_dataset(ROOT / "data_sim")
    env = environments(episodes)
    y = np.array([e.label for e in episodes])
    F = pd.DataFrame([candidate_inputs(e) for e in episodes])
    out = ROOT / "reports/shared_score"
    out.mkdir(parents=True, exist_ok=True)

    rows, picked = [], Counter()
    n_folds = 0
    for seed in SEEDS:
        for scenario, folds in make_splits(env, y, seed).items():
            for method, run in METHODS.items():
                s = np.full(len(y), np.nan)
                for train, test in folds:
                    s[test], cols = run(F, y, env, train, test)
                    if scenario == "mixed_cv" and method == "v3, shared inputs (k=5)":
                        picked.update(cols)
                        n_folds += 1
                done = np.isfinite(s)
                base = {k: v for k, v in metrics(y[done], s[done] / 100).items()
                        if k in ("accuracy", "balanced_accuracy", "auc")}
                row = dict(seed=seed, scenario=scenario, method=method, **base)
                for name in ("real", "sim"):
                    m = done & (env == name)
                    if m.any():
                        row[f"auc_{name}"] = env_auc(y, s, env, name)
                        row[f"acc_{name}"] = float(((s[m] >= 50) == y[m]).mean())
                        row[f"pred_success_{name}"] = float((s[m] >= 50).mean())
                rows.append(row)

    raw = pd.DataFrame(rows)
    cols = ["accuracy", "balanced_accuracy", "auc", "auc_real", "auc_sim", "acc_real", "acc_sim", "pred_success_sim"]
    summary = raw.groupby(["scenario", "method"], sort=False)[cols].mean().round(3)
    raw.to_csv(out / "per_seed.csv", index=False)
    summary.to_csv(out / "summary.csv")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(summary.to_string())

    print(f"\nInputs chosen by v3 (k=5) over {n_folds} mixed-CV training folds:")
    for c, n in picked.most_common():
        print(f"  {c:22s} {n}/{n_folds}")

    final = SharedScore(k=5).fit(F, y, env)
    print("\nDemo model (fitted on all 91 episodes, in-sample AUC per environment):")
    for c, d in final.directions_.items():
        aucs = "  ".join(f"{n} {roc_auc_score(y[env == n], F[c][env == n]):.3f}" for n in ("real", "sim"))
        print(f"  {c:22s} direction {int(d):+d}   {aucs}")
    final.model_.save(out / "params_v3.json")
    print(f"\nOutputs: {out}")


if __name__ == "__main__":
    main()
