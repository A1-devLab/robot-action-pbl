"""Look at which left-arm/hand joints move in each phase. Labels are NOT used anywhere.

Run from the repo root: python -m experiments.phase_joint_plots
Outputs (reports/phase_joint/):
    fig1_alignment_compare.png   whole-episode 0-1 vs phase-wise 0-1 time alignment
    fig2_phase_activity.png      heatmap: how much each joint moves in each phase
    fig3_phase_trajectories.png  every episode's trajectory per phase x joint
    phase_activity.csv           numbers behind fig2
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase_joint"

from src.data import load_dataset
from src.phases import segment, state_series

PHASES = ("reach", "grasp", "hold", "release", "retract")
JOINTS = ("l_sh_p", "l_sh_r", "l_sh_y", "l_el_p", "l_wr_y", "l_wr_p", "l_wr_r",
          "l_hand_index", "l_hand_middle", "l_hand_ring", "l_hand_pinky",
          "l_hand_thumb_y", "l_hand_thumb_p")
N_POINTS = 20   # samples per phase after phase-wise 0-1 normalisation


def phase_bounds(p):
    """Frame ranges [start, end) of the five phases."""
    return {"reach": (0, p.close_start), "grasp": (p.close_start, p.close_end),
            "hold": (p.close_end, p.open_start), "release": (p.open_start, p.open_end),
            "retract": (p.open_end, p.n_frames)}


def resample(x, n=N_POINTS):
    """Stretch a piece of signal to n points on 0-1 time (linear interpolation)."""
    if len(x) == 0:
        return np.full(n, np.nan)
    if len(x) == 1:
        return np.full(n, x[0])
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(x)), x)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    episodes = load_dataset(ROOT / "data")
    data = []   # one dict per episode: joint -> full series, plus phase bounds
    for e in episodes:
        data.append({"id": e.episode_id, "bounds": phase_bounds(segment(e)),
                     "S": {j: state_series(e, j) for j in JOINTS}})

    # ---- phase activity: mean (over episodes) of max-min within the phase
    #      and between-episode spread of the aligned trajectory
    within, between = {}, {}
    aligned = {(ph, j): [] for ph in PHASES for j in JOINTS}
    for d in data:
        for ph, (a, b) in d["bounds"].items():
            for j in JOINTS:
                seg = d["S"][j][a:b]
                aligned[(ph, j)].append(resample(seg))
                within.setdefault((ph, j), []).append(np.ptp(seg) if len(seg) else np.nan)
    for key, rows in aligned.items():
        between[key] = float(np.nanmean(np.nanstd(np.vstack(rows), axis=0)))
    W = pd.DataFrame({ph: [np.nanmean(within[(ph, j)]) for j in JOINTS] for ph in PHASES}, index=JOINTS)
    B = pd.DataFrame({ph: [between[(ph, j)] for j in JOINTS] for ph in PHASES}, index=JOINTS)
    dur = pd.DataFrame([{ph: (b - a) / 30 for ph, (a, b) in d["bounds"].items()} for d in data])
    pd.concat({"within_range_rad": W, "between_episode_std_rad": B}, axis=1).round(3).to_csv(OUT / "phase_activity.csv")

    # ---- fig 1: alignment comparison for elbow pitch
    j = "l_el_p"
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for d in data:
        x = d["S"][j]
        axes[0].plot(np.linspace(0, 1, len(x)), x, color="0.3", alpha=0.35, lw=0.8)
        y = np.concatenate([resample(d["S"][j][a:b]) for a, b in d["bounds"].values()])
        axes[1].plot(np.arange(len(y)), y, color="0.3", alpha=0.35, lw=0.8)
    axes[0].set_title("(a) whole episode stretched to 0-1\nsame x = different action per episode")
    axes[0].set_xlabel("normalised time (whole episode)")
    for k, ph in enumerate(PHASES):
        axes[1].axvline(k * N_POINTS, color="tab:red", lw=0.8, ls="--")
        axes[1].text(k * N_POINTS + N_POINTS / 2, axes[1].get_ylim()[1], ph, ha="center", va="bottom", fontsize=9)
    axes[1].set_title("(b) each phase stretched to 0-1 separately\n", fontsize=11)
    axes[1].set_xticks([])
    axes[1].set_xlabel(f"phase-wise normalised time ({N_POINTS} points per phase)")
    for ax in axes:
        ax.set_ylabel(f"{j} state (rad)")
    fig.suptitle("Left elbow pitch, all 48 episodes (no success/fail colouring)", y=1.06)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_alignment_compare.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- fig 2: activity heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, M, title in ((axes[0], W, "how much the joint moves inside the phase\n(mean of max-min, rad)"),
                         (axes[1], B, "how differently episodes move\n(between-episode std after alignment, rad)")):
        im = ax.imshow(M.values, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(PHASES)), [f"{p}\n{dur[p].median():.1f}s" for p in PHASES])
        ax.set_yticks(range(len(JOINTS)), JOINTS)
        for r in range(M.shape[0]):
            for c in range(M.shape[1]):
                v = M.values[r, c]
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if v > np.nanmax(M.values) * 0.6 else "black")
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.suptitle("Left arm/hand activity per phase (labels not used; column label = median duration)")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_phase_activity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- fig 3: trajectories grid
    fig, axes = plt.subplots(len(JOINTS), len(PHASES), figsize=(14, 2.0 * len(JOINTS)), sharex=True)
    t = np.linspace(0, 1, N_POINTS)
    for r, jn in enumerate(JOINTS):
        for c, ph in enumerate(PHASES):
            ax = axes[r, c]
            M = np.vstack(aligned[(ph, jn)])
            ax.plot(t, M.T, color="0.4", alpha=0.25, lw=0.7)
            ax.plot(t, np.nanmedian(M, axis=0), color="black", lw=1.6)
            if r == 0:
                ax.set_title(ph)
            if c == 0:
                ax.set_ylabel(jn, fontsize=8)
            ax.tick_params(labelsize=7)
    fig.suptitle("Each phase stretched to 0-1; grey = 48 episodes, black = median (no labels)", y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_phase_trajectories.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    print("median phase durations (s):")
    print(dur.median().round(2).to_string())
    print("\nwithin-phase range (rad):")
    print(W.round(2).to_string())
    print("\nbetween-episode std (rad):")
    print(B.round(2).to_string())


if __name__ == "__main__":
    main()
