"""Checks behind the v3 score and clusters (reports/score_v3): chance, tuning, design.

All checks use the task-7 mixed CV (experiments.domain_evaluation.make_splits) and re-select
the inputs inside every training fold, like experiments/score_v3_report.py.

1. Lucky split?        The same CV over N_SPLITS seeds instead of three.
2. Chance?             Permutation test. The labels of one environment are shuffled (the
                       other keeps its labels), the whole procedure is repeated and the AUC
                       inside the shuffled environment is recorded; p = share of shuffles
                       that reach the observed AUC (statistic: mean over seeds 42 43 44, as
                       in the report). Sim is also tested with labels shuffled only among
                       episodes with the same episode number mod 3: the sim labels follow
                       that cycle (success 12/16, 5/15, 0/12), which the logs cannot know,
                       so this asks whether the score explains anything beyond the cycle.
                       The episode number is used here only to shuffle, never as an input.
3. Tuning?             k = 2..7 and "all", ranking by mean instead of weakest strength,
                       strength weights instead of equal weights.
4. Design?             Ablation of the shared-direction rule: inputs chosen per environment
                       on its own labels. Baseline: logistic regression on all 13 candidates
                       standardized per environment.
5. Cluster axes?       Bootstrap stability (as in score_v3_report.py) of KMeans(3) on the
                       three v3 axes and on (carry, release) only.

The selection rule and the score are re-implemented with NumPy because thousands of refits
are needed; main() first checks that this gives exactly the scores of
src.score_shared.SharedScore on the real labels.

Outputs (reports/score_v3/): checks_cv.csv, checks_sensitivity.csv (parts 1, 3, 4),
checks_permutation.csv (2), checks_clusters.csv (5).
Run: python -m experiments.score_v3_checks [--only cv|permutation|clusters]   (a few minutes)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, silhouette_score

from experiments.domain_evaluation import make_splits
from src.cluster_v3 import AXES
from src.data import load_dataset
from src.score_env import environments
from src.score_shared import SharedScore, candidate_inputs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/score_v3"
SEEDS = (42, 43, 44)
N_SPLITS = 200
CLIP = 3.0
ENVS = ("real", "sim")


def auc(y: np.ndarray, x: np.ndarray) -> float:
    """Same value as sklearn's roc_auc_score (ties get the average rank)."""
    ranks = rankdata(x)
    n1 = int(y.sum())
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def select(X, y, env, k=5, max_corr=0.9, rank="min"):
    """src.score_shared.select_shared_inputs on arrays -> (columns, directions, strengths)."""
    names = [e for e in np.unique(env) if len(np.unique(y[env == e])) == 2]
    rows = {}
    for j in range(X.shape[1]):
        if any(X[env == e, j].std() == 0 for e in names):
            continue
        dev = np.array([auc(y[env == e], X[env == e, j]) for e in names]) - 0.5
        if dev[0] != 0 and np.all(np.sign(dev) == np.sign(dev[0])):
            strength = np.abs(dev).min() if rank == "min" else np.abs(dev).mean()
            rows[j] = (float(strength), float(np.sign(dev[0])))
    ranked = sorted(rows, key=lambda j: rows[j][0], reverse=True)
    if not ranked:
        return [], [], []
    Z = X[:, ranked].astype(float).copy()
    for e in np.unique(env):
        m = env == e
        std = Z[m].std(axis=0)
        Z[m] = (Z[m] - Z[m].mean(axis=0)) / np.where(std == 0, 1.0, std)
    corr = np.abs(np.corrcoef(Z, rowvar=False)) if len(ranked) > 1 else np.ones((1, 1))
    chosen: list[int] = []
    for a, j in enumerate(ranked):
        if all(corr[a, ranked.index(other)] < max_corr for other in chosen):
            chosen.append(j)
        if len(chosen) == k:
            break
    return chosen, [rows[j][1] for j in chosen], [rows[j][0] for j in chosen]


def score(X_ref, X, columns, directions, weights=None):
    """0-100 score of rows X against the reference rows X_ref (one environment)."""
    d = np.asarray(directions, dtype=float)
    w = np.ones(len(columns)) if weights is None else np.asarray(weights, dtype=float)
    mean, std = X_ref[:, columns].mean(axis=0), X_ref[:, columns].std(axis=0)
    std = np.where(std == 0, 1.0, std)

    def s(A):
        return (np.clip(d * (A[:, columns] - mean) / std, -CLIP, CLIP) * w).sum(axis=1) / w.sum()

    return 100.0 * norm.cdf(s(X) / (float(s(X_ref).std()) or 1.0))


def oof(X, y, env, folds, kind="shared", k=5, rank="min", weighted=False, C=1.0):
    """Out-of-fold 0-100 scores. A fold with no usable input scores 50 (no information)."""
    out = np.full(len(y), 50.0)
    for train, test in folds:
        Xa, ya, ea, eb = X[train], y[train], env[train], env[test]
        if kind == "logistic":      # all candidates, standardized per environment
            Za, Zb = np.zeros(Xa.shape), np.zeros(X[test].shape)
            for e in np.unique(ea):
                mean, std = Xa[ea == e].mean(axis=0), Xa[ea == e].std(axis=0)
                std = np.where(std == 0, 1.0, std)
                Za[ea == e], Zb[eb == e] = (Xa[ea == e] - mean) / std, (X[test][eb == e] - mean) / std
            out[test] = 100.0 * LogisticRegression(C=C, max_iter=2000).fit(Za, ya).predict_proba(Zb)[:, 1]
            continue
        if kind == "shared":
            chosen = select(Xa, ya, ea, k, rank=rank)
        for e in np.unique(eb):
            m = ea == e
            if kind == "per_environment":   # no shared-direction rule: this environment only
                chosen = select(Xa[m], ya[m], ea[m], k, rank=rank)
            columns, directions, strengths = chosen
            if columns:
                out[test[eb == e]] = score(Xa[m], X[test][eb == e], columns, directions,
                                           strengths if weighted else None)
    return out


def env_auc(s, y, env) -> dict[str, float]:
    return {e: auc(y[env == e], s[env == e]) for e in ENVS}


def seed_mean_auc(X, y, env, seeds=SEEDS, **kw) -> dict[str, float]:
    runs = [env_auc(oof(X, y, env, make_splits(env, y, seed)["mixed_cv"], **kw), y, env) for seed in seeds]
    return {e: float(np.mean([r[e] for r in runs])) for e in ENVS}


def shuffled(y, groups, rng):
    """Copy of y with labels permuted inside every group with id >= 0."""
    out = y.copy()
    for g in np.unique(groups[groups >= 0]):
        idx = np.flatnonzero(groups == g)
        out[idx] = rng.permutation(y[idx])
    return out


def permutation_test(X, y, env, target, groups, n, seed=0) -> dict:
    observed = seed_mean_auc(X, y, env)[target]
    rng = np.random.default_rng(seed)
    null = np.array([seed_mean_auc(X, shuffled(y, groups, rng), env)[target] for _ in range(n)])
    return {"observed_auc": observed, "null_mean": null.mean(), "null_sd": null.std(),
            "null_p95": np.percentile(null, 95), "n_permutations": n,
            "p_value": (1 + int((null >= observed).sum())) / (n + 1)}


def cluster_stability(Z, n=200, seed=0) -> dict:
    def labels(fit_rows):
        return KMeans(3, n_init=50, random_state=0).fit(fit_rows).predict(Z)
    full = labels(Z)
    rng = np.random.default_rng(seed)
    aris = [adjusted_rand_score(full, labels(Z[rng.integers(0, len(Z), len(Z))])) for _ in range(n)]
    return {"bootstrap_ari_mean": float(np.mean(aris)), "bootstrap_ari_p5": float(np.percentile(aris, 5)),
            "silhouette": float(silhouette_score(Z, full)), "labels": full}


V3 = "v3: shared direction, k=5, equal weights"
VARIANTS = {
    V3: dict(k=5),
    "k=2": dict(k=2), "k=3": dict(k=3), "k=4": dict(k=4), "k=6": dict(k=6), "k=7": dict(k=7),
    "all inputs with a shared direction": dict(k=99),
    "k=5, ranked by mean strength": dict(k=5, rank="mean"),
    "k=5, strength weights": dict(k=5, weighted=True),
    "ablation: chosen per environment, k=5": dict(kind="per_environment", k=5),
    "ablation: chosen per environment, k=3": dict(kind="per_environment", k=3),
    "baseline: logistic regression, 13 inputs, C=1": dict(kind="logistic", C=1.0),
    "baseline: logistic regression, 13 inputs, C=0.1": dict(kind="logistic", C=0.1),
}


def check_cv(X, y, env, n_splits: int) -> None:
    """1, 3, 4: every variant on the same splits."""
    splits = [make_splits(env, y, seed)["mixed_cv"] for seed in range(n_splits)]
    per_split, rows = {}, []
    for name, kw in VARIANTS.items():
        S = [oof(X, y, env, folds, **kw) for folds in splits]
        A = pd.DataFrame([env_auc(s, y, env) for s in S])
        acc = pd.DataFrame([{e: float(((s[env == e] >= 50) == y[env == e]).mean()) for e in ENVS} for s in S])
        per_split[name] = A
        base = per_split[V3]
        rows.append({"variant": name, **{f"auc_{e}": A[e].mean() for e in ENVS},
                     **{f"auc_{e}_sd": A[e].std(ddof=0) for e in ENVS},
                     **{f"accuracy_{e}": acc[e].mean() for e in ENVS},
                     **{f"splits_better_than_v3_{e}": int((A[e] > base[e]).sum()) for e in ENVS}})
    sensitivity = pd.DataFrame(rows).round(3)
    sensitivity.to_csv(OUT / "checks_sensitivity.csv", index=False)
    cv = per_split[V3].describe(percentiles=[0.05, 0.5, 0.95]).loc[
        ["mean", "std", "5%", "50%", "95%", "min", "max"]].round(3)
    cv.to_csv(OUT / "checks_cv.csv")
    print(f"\n1. v3 AUC inside each environment over {n_splits} splits:\n{cv.to_string()}")
    print(f"\n3-4. Variants over the same {n_splits} splits (mean):\n{sensitivity.to_string(index=False)}")


def check_permutation(X, y, env, number, n: int) -> None:
    """2: labels shuffled inside one environment, and for sim also inside number mod 3."""
    is_sim = env == "sim"
    tests = {"sim labels shuffled": ("sim", np.where(is_sim, 0, -1), n),
             "real labels shuffled": ("real", np.where(is_sim, -1, 0), n),
             "sim labels shuffled within episode number mod 3": ("sim", np.where(is_sim, number % 3, -1), n // 2)}
    table = pd.DataFrame([{"test": name, "environment": target, **permutation_test(X, y, env, target, groups, count)}
                          for name, (target, groups, count) in tests.items()]).round(4)
    table.to_csv(OUT / "checks_permutation.csv", index=False)
    cycle = ", ".join(f"{int(y[is_sim & (number % 3 == r)].sum())}/{int((is_sim & (number % 3 == r)).sum())}"
                      for r in range(3))
    print(f"\nsim success by episode number mod 3 (0, 1, 2): {cycle}")
    print(f"\n2. Permutation tests (statistic: mean AUC over seeds {SEEDS}):\n{table.to_string(index=False)}")


def check_clusters(F, y, env) -> None:
    """5: demo model fitted on all labelled episodes, as in score_v3_report.py."""
    Z = SharedScore(k=5).fit(F, y, env).group_z(F, env)
    rows = []
    for name, axes in (("grasp, carry, release (before 12/8)", ["grasp", "carry", "release"]),
                       ("carry, release (demo)", list(AXES))):
        result = cluster_stability(Z[axes].to_numpy(dtype=float))
        c = result.pop("labels")
        order = np.argsort([-y[c == k].mean() for k in range(3)])       # by overall success rate
        rows.append({"axes": name, **result, "ari_with_environment": adjusted_rand_score(env, c),
                     "sizes": " / ".join(str(int((c == k).sum())) for k in order),
                     **{f"success_rate_{e}": " / ".join(f"{y[(c == k) & (env == e)].mean():.2f}" for k in order)
                        for e in ENVS}})
    table = pd.DataFrame(rows).round(3)
    table.to_csv(OUT / "checks_clusters.csv", index=False)
    print(f"\n5. KMeans(3) by axes (clusters ordered by success rate):\n{table.to_string(index=False)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=["cv", "permutation", "clusters"], default=None,
                        help="run one part (default: all three)")
    parser.add_argument("--splits", type=int, default=N_SPLITS)
    parser.add_argument("--permutations", type=int, default=1000)
    args = parser.parse_args()
    if args.splits < 1 or args.permutations < 2:
        parser.error("--splits must be at least 1 and --permutations at least 2")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200, "display.max_columns", 20)
    episodes = load_dataset(ROOT / "data") + load_dataset(ROOT / "data_sim")
    env = environments(episodes)
    y = np.array([e.label for e in episodes])
    number = np.array([int(e.episode_id.split("_")[-1]) for e in episodes])
    F = pd.DataFrame([candidate_inputs(e) for e in episodes])
    X = F.to_numpy(dtype=float)

    for seed in SEEDS:      # the NumPy version must reproduce the team's classes exactly
        team = np.full(len(y), np.nan)
        folds = make_splits(env, y, seed)["mixed_cv"]
        for train, test in folds:
            model = SharedScore(k=5).fit(F.iloc[train], y[train], env[train])
            team[test] = model.score(F.iloc[test], env[test]).to_numpy()
        np.testing.assert_allclose(oof(X, y, env, folds), team, rtol=0, atol=1e-9)
    print("NumPy re-implementation gives the scores of src.score_shared.SharedScore (seeds 42 43 44)")

    if args.only in (None, "cv"):
        check_cv(X, y, env, args.splits)
    if args.only in (None, "permutation"):
        check_permutation(X, y, env, number, args.permutations)
    if args.only in (None, "clusters"):
        check_clusters(F, y, env)
    print(f"\nOutputs: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
