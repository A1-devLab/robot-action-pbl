"""Figures used by the top-level README (docs/figures/).

fig_model_auc.png  AUC inside each environment for four methods on the SAME splits:
                   the task-7 mixed CV of experiments/domain_evaluation.py (5-fold, stratified
                   by environment x label, seeds 42 43 44).
                   - v2 score, logistic regression on 10 phase features, PyTorch LSTM:
                     out-of-fold predictions saved in reports/domain_evaluation_torch/
                     task7_predictions.csv (PyTorch 2.15 run of PR #7's src/lstm.py)
                   - v3 score: recomputed here with src.score_shared on the identical folds
                     (inputs re-selected inside every training fold)
                   AUC is computed inside each environment and averaged over the 3 seeds.
fig_real_vs_sim_grip.png  copy of reports/real_vs_sim/fig_grip_curves.png
                   (python -m experiments.eda_real_vs_sim)
Run from the repo root: python -m experiments.readme_figures
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from experiments.domain_evaluation import make_splits  # noqa: E402
from src.data import load_dataset  # noqa: E402
from src.preprocess import environment  # noqa: E402
from src.score_shared import SharedScore, candidate_inputs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures"
PREDICTIONS = ROOT / "reports/domain_evaluation_torch/task7_predictions.csv"
SEEDS = (42, 43, 44)
COLORS = {"real": "#257de0", "sim": "#f47230"}
TEXT, MUTED, GRID = "#191919", "#6b6b6b", "#e6e6e6"
METHODS = [("v2_score", "v2 score\n(real labels picked inputs)"),
           ("lstm", "LSTM\n(PyTorch, PR #7)"),
           ("logistic_phase", "logistic regression\n(10 phase features)"),
           ("v3", "v3 score\n(demo model)")]


def saved_auc() -> pd.DataFrame:
    p = pd.read_csv(PREDICTIONS)
    p = p[p.scenario == "mixed_cv"]
    rows = []
    for (model, seed), g in p.groupby(["model", "seed"]):
        for env in ("real", "sim"):
            e = g[g.environment == env]
            rows.append({"model": model, "seed": seed, "environment": env,
                         "auc": roc_auc_score(e.label, e.value),
                         "accuracy": float((e.prediction == e.label).mean())})
    return pd.DataFrame(rows)


def v3_auc() -> pd.DataFrame:
    episodes = load_dataset(ROOT / "data") + load_dataset(ROOT / "data_sim")
    env = np.array([environment(e) for e in episodes])
    y = np.array([e.label for e in episodes])
    F = pd.DataFrame([candidate_inputs(e) for e in episodes])
    rows = []
    for seed in SEEDS:
        s = np.full(len(y), np.nan)
        for train, test in make_splits(env, y, seed)["mixed_cv"]:
            model = SharedScore(k=5).fit(F.iloc[train], y[train], env[train])
            s[test] = model.score(F.iloc[test], env[test]).to_numpy()
        for name in ("real", "sim"):
            m = env == name
            rows.append({"model": "v3", "seed": seed, "environment": name,
                         "auc": roc_auc_score(y[m], s[m]), "accuracy": float(((s[m] >= 50) == y[m]).mean())})
    return pd.DataFrame(rows)


def model_auc_figure(table: pd.DataFrame) -> None:
    mean = table.groupby(["model", "environment"]).auc.mean().unstack()
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    x = np.arange(len(METHODS))
    width = 0.36
    for k, env in enumerate(("real", "sim")):
        values = [mean.loc[m, env] for m, _ in METHODS]
        bars = ax.bar(x + (k - 0.5) * (width + 0.02), values, width, color=COLORS[env],
                      label=f"inside {env}", zorder=3)
        ax.bar_label(bars, fmt="%.2f", fontsize=8.5, color=TEXT, padding=2)
    ax.axhline(0.5, color=MUTED, lw=1, ls="--", zorder=2)
    ax.set_xlim(-0.6, len(METHODS) - 0.05)
    ax.text(len(METHODS) - 0.08, 0.51, "chance\n(0.5)", ha="right", va="bottom", fontsize=7.5, color=MUTED)
    ax.set_xticks(x, [label for _, label in METHODS], fontsize=8.5, color=TEXT)
    ax.set_ylim(0, 1.08)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("AUC inside the environment", fontsize=9, color=TEXT)
    ax.set_title("Same splits (mixed 5-fold CV, seeds 42/43/44): does the model rank success above failure "
                 "in each environment?", fontsize=9.5, color=TEXT, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=8.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.02))
    fig.tight_layout()
    fig.savefig(OUT / "fig_model_auc.png", dpi=150)
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.concat([saved_auc(), v3_auc()], ignore_index=True)
    summary = table.groupby(["model", "environment"])[["auc", "accuracy"]].mean().round(3).unstack()
    summary.to_csv(OUT / "model_auc.csv")
    print(summary.to_string())
    model_auc_figure(table)
    grip = ROOT / "reports/real_vs_sim/fig_grip_curves.png"
    if grip.exists():
        shutil.copy(grip, OUT / "fig_real_vs_sim_grip.png")
    else:
        print("run `python -m experiments.eda_real_vs_sim` first for fig_real_vs_sim_grip.png")
    print(f"Outputs: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
