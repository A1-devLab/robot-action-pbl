"""Demo model v3 (score + clusters for both environments) and the evidence for the report.

1. Fits the v3 score on all 91 labelled episodes (real 48 + sim 43) and saves the demo
   parameters: reports/score_v3/params.json (read by src.demo --version v3).
2. Out-of-fold v3 scores on the task-7 mixed CV (experiments/domain_evaluation.make_splits,
   seeds 42 43 44; inputs selected inside each training fold): accuracy and AUC inside each
   environment, also without the 8 ambiguous sim episodes (task 5 review).
3. Clusters (src.cluster_v3) on the carry and release v3 sub-scores: size, success rate and environment
   mix per cluster, ARI with environment / label, bootstrap stability.
4. The demo itself (src.demo, v3) run on data/ and data_sim/: in-sample check that the
   saved parameters and the demo code give the expected output.

Outputs (reports/score_v3/): params.json, oof_summary.csv, cluster_profiles.csv,
episodes.csv, fig_scores.png, fig_clusters.png. Run: python -m experiments.score_v3_report
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score  # noqa: E402

from experiments.domain_evaluation import make_splits  # noqa: E402
from src.cluster_v3 import AXES, NAMES, SharedClusterer  # noqa: E402
from src.data import load_dataset  # noqa: E402
from src.demo import build_pipeline, run  # noqa: E402
from src.score_env import environments  # noqa: E402
from src.score_shared import SharedScore, candidate_inputs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/score_v3"
SEEDS = (42, 43, 44)
K = 5
# Task 5 review: originally success, but video quality too low to judge the rotation.
AMBIGUOUS_SIM = {f"episode_{n:06d}" for n in (6, 7, 9, 12, 15, 21, 30, 48)}
COLORS = {"real": "#257de0", "sim": "#f47230"}


def oof_scores(F, y, env, seed):
    s = np.full(len(y), np.nan)
    for train, test in make_splits(env, y, seed)["mixed_cv"]:
        m = SharedScore(k=K).fit(F.iloc[train], y[train], env[train])
        s[test] = m.score(F.iloc[test], env[test]).to_numpy()
    return s


def summarize_oof(S, y, env, keep):
    rows = []
    for subset, mask in (("all", np.ones(len(y), bool)), ("without ambiguous", keep)):
        for name in ("real", "sim", "both"):
            m = mask & ((env == name) if name != "both" else True)
            accs = [((s[m] >= 50) == y[m]).mean() for s in S]
            aucs = [roc_auc_score(y[m], s[m]) for s in S]
            rows.append({"subset": subset, "environment": name, "n": int(m.sum()),
                         "accuracy": np.mean(accs), "accuracy_sd": np.std(accs),
                         "auc": np.mean(aucs), "auc_sd": np.std(aucs)})
    return pd.DataFrame(rows).round(3)


def bootstrap_stability(Z, n=200, seed=0):
    full = SharedClusterer().fit(Z).predict(Z)
    rng = np.random.default_rng(seed)
    aris = []
    for _ in range(n):
        idx = rng.integers(0, len(Z), len(Z))
        aris.append(adjusted_rand_score(full, SharedClusterer().fit(Z.iloc[idx]).predict(Z)))
    return float(np.mean(aris)), float(np.percentile(aris, 5))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    episodes = load_dataset(ROOT / "data") + load_dataset(ROOT / "data_sim")
    env = environments(episodes)
    y = np.array([e.label for e in episodes])
    ids = np.array([e.episode_id for e in episodes])
    keep = ~((env == "sim") & np.isin(ids, list(AMBIGUOUS_SIM)))
    F = pd.DataFrame([candidate_inputs(e) for e in episodes])

    # 1. demo model
    final = SharedScore(k=K).fit(F, y, env)
    final.model_.save(OUT / "params.json")
    print("v3 inputs (all 91 episodes):")
    for c, d in final.directions_.items():
        aucs = "  ".join(f"{n} {roc_auc_score(y[env == n], F[c][env == n]):.3f}" for n in ("real", "sim"))
        print(f"  {c:22s} {int(d):+d}   {aucs}")

    # 2. out-of-fold scores
    S = [oof_scores(F, y, env, seed) for seed in SEEDS]
    oof = summarize_oof(S, y, env, keep)
    oof.to_csv(OUT / "oof_summary.csv", index=False)
    print("\nMixed 5-fold CV, out-of-fold v3 score (mean over seeds):")
    print(oof.to_string(index=False))

    # 3. clusters
    Z = final.group_z(F, env)[list(AXES)]
    clusterer = SharedClusterer().fit(Z)
    c = clusterer.predict(Z)
    stab_mean, stab_p5 = bootstrap_stability(Z)
    profile = []
    for k in sorted(NAMES):
        m = c == k
        row = {"cluster": k, "name": NAMES[k], "n": int(m.sum()),
               **{f"centre_{a}": clusterer.centres_.loc[k, a] for a in AXES},
               "success_rate": y[m].mean()}
        for name in ("real", "sim"):
            mm = m & (env == name)
            row[f"n_{name}"] = int(mm.sum())
            row[f"success_rate_{name}"] = y[mm].mean() if mm.any() else np.nan
        profile.append(row)
    profile = pd.DataFrame(profile).round(3)
    profile.to_csv(OUT / "cluster_profiles.csv", index=False)
    print("\nClusters (fitted on all 91, labels not used):")
    print(profile.to_string(index=False))
    print(f"ARI with environment {adjusted_rand_score(env, c):.3f}, with label {adjusted_rand_score(y, c):.3f}, "
          f"silhouette {silhouette_score(Z, c):.3f}, bootstrap ARI mean {stab_mean:.3f} (5th pct {stab_p5:.3f})")

    # 4. the demo itself
    pipeline = build_pipeline("v3")
    demo = pd.concat([run(load_dataset(ROOT / "data"), pipeline), run(load_dataset(ROOT / "data_sim"), pipeline)],
                     ignore_index=True)
    demo["ambiguous"] = (demo["environment"] == "sim") & demo["episode_id"].isin(AMBIGUOUS_SIM)
    cols = ["episode_id", "environment", "label", "ambiguous", "status", "score", *pipeline.sub_columns,
            "prediction", "correct", "cluster", "cluster_name"]
    demo[cols].round(2).to_csv(OUT / "episodes.csv", index=False)
    assert (demo["cluster"].astype(int).to_numpy() == c).all(), "demo clusters differ from the experiment"
    print("\nDemo (v3) on the labelled data, in-sample:")
    for name, part in demo.groupby("environment"):
        print(f"  {name}: status {part['status'].value_counts().to_dict()}, accuracy {part['correct'].mean():.3f}, "
              f"predicted success {(part['prediction'] == 'success').mean():.2f} (true {part['label'].mean():.2f})")

    # figures
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    s = S[0]
    for ax, name in zip(axes, ("real", "sim")):
        for x, label in enumerate((0, 1)):
            m = (env == name) & (y == label)
            jitter = np.random.default_rng(x).uniform(-0.12, 0.12, m.sum())
            ax.boxplot(s[m], positions=[x], widths=0.5, showfliers=False)
            amb = m & ~keep
            ax.scatter(x + jitter, s[m], s=14, color=COLORS[name], alpha=0.7)
            if amb.any():
                ax.scatter(x + jitter[~keep[m]], s[amb], s=40, facecolors="none", edgecolors="k",
                           label="ambiguous (task 5)")
                ax.legend(loc="upper left", fontsize=8)
        ax.axhline(50, color="grey", ls="--", lw=1)
        auc = roc_auc_score(y[env == name], s[env == name])
        ax.set_xticks([0, 1], ["fail", "success"])
        ax.set_title(f"{name}: out-of-fold v3 score (AUC {auc:.2f}, seed 42)", fontsize=10)
    axes[0].set_ylabel("score (0-100, >= 50 -> success)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_scores.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    width = 0.25
    for i, a in enumerate(AXES):
        axes[0].bar(np.arange(3) + (i - (len(AXES) - 1) / 2) * width, clusterer.centres_[a], width, label=a)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xticks(range(3), [str(k) + "\n" + NAMES[k].replace(", ", ",\n") for k in range(3)], fontsize=8)
    axes[0].set_ylabel("centre (oriented z, own environment)")
    axes[0].legend(fontsize=8)
    axes[0].set_title("cluster centres", fontsize=10)
    for i, name in enumerate(("real", "sim")):
        axes[1].bar(np.arange(3) + (i - 0.5) * 0.35, profile[f"success_rate_{name}"], 0.35,
                    color=COLORS[name], label=name)
        for k in range(3):
            axes[1].text(k + (i - 0.5) * 0.35, profile.loc[k, f"success_rate_{name}"] + 0.02,
                         f"n={profile.loc[k, f'n_{name}']}", ha="center", fontsize=8)
    axes[1].set_xticks(range(3), [str(k) for k in range(3)])
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("success rate (labels used only here)")
    axes[1].legend(fontsize=8)
    axes[1].set_title("success rate per cluster and environment", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_clusters.png", dpi=130)
    plt.close(fig)
    print(f"\nOutputs: {OUT}")


if __name__ == "__main__":
    main()
