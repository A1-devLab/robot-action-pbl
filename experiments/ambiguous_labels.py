"""Task 5: keep or drop the 8 ambiguous sim labels? (evaluated on the clear episodes only)

The demo test set contains only clear episodes (notice 12/3), so both training rules are
evaluated on the 83 clear episodes (48 real + 35 sim):
  - "train on all 91"      the labels are kept as provided (demo model)
  - "train without the 8"  the 8 sim episodes whose label the team could not confirm from
                           the videos (6, 7, 9, 12, 15, 21, 30, 48, all labelled success)
                           are removed from every training fold
Model: src.score_shared.SharedScore(k=5) (inputs selected inside each training fold, per-
environment reference). 40 seeds x 5-fold CV stratified by environment x label; the two
rules use identical folds, so the difference is paired.
Outputs: reports/ambiguous_labels/ (not committed). Run: python -m experiments.ambiguous_labels
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.data import load_dataset
from src.preprocess import environment
from src.score_shared import SharedScore, candidate_inputs

ROOT = Path(__file__).resolve().parents[1]
AMBIGUOUS = tuple(f"episode_{n:06d}" for n in (6, 7, 9, 12, 15, 21, 30, 48))
SEEDS = range(40)


def main() -> int:
    episodes = load_dataset(ROOT / "data") + load_dataset(ROOT / "data_sim")
    env = np.array([environment(e) for e in episodes])
    y = np.array([e.label for e in episodes])
    amb = np.array([env[i] == "sim" and e.episode_id in AMBIGUOUS for i, e in enumerate(episodes)])
    F = pd.DataFrame([candidate_inputs(e) for e in episodes])
    strata = np.char.add(env.astype(str), y.astype(str))
    rows = []
    for seed in SEEDS:
        for rule in ("train on all 91", "train without the 8"):
            s = np.full(len(y), np.nan)
            for train, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(F, strata):
                fit = train[~amb[train]] if rule == "train without the 8" else train
                model = SharedScore(k=5).fit(F.iloc[fit], y[fit], env[fit])
                s[test] = model.score(F.iloc[test], env[test]).to_numpy()
            row = {"seed": seed, "rule": rule, "acc_clear": float(((s[~amb] >= 50) == y[~amb]).mean()),
                   "ambiguous_scored_success": float((s[amb] >= 50).mean())}
            for name in ("real", "sim"):
                m = ~amb & (env == name)
                row[f"acc_{name}"] = float(((s[m] >= 50) == y[m]).mean())
                row[f"auc_{name}"] = roc_auc_score(y[m], s[m])
            rows.append(row)
    raw = pd.DataFrame(rows)
    out = ROOT / "reports/ambiguous_labels"
    out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out / "per_seed.csv", index=False)
    cols = ["acc_clear", "acc_real", "acc_sim", "auc_real", "auc_sim", "ambiguous_scored_success"]
    summary = raw.groupby("rule", sort=False)[cols].agg(["mean", "std"]).round(3)
    summary.to_csv(out / "summary.csv")
    print(f"ambiguous episodes found: {int(amb.sum())}, evaluated on {int((~amb).sum())} clear episodes")
    with pd.option_context("display.width", 200):
        print(summary.to_string())
    paired = (raw[raw.rule == "train without the 8"].set_index("seed")[cols[:5]]
              - raw[raw.rule == "train on all 91"].set_index("seed")[cols[:5]])
    print("\npaired difference (without - all), mean +- sd over seeds:")
    print(paired.agg(["mean", "std"]).round(3).to_string())
    print(f"\nOutputs: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
