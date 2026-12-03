"""Task 3: how the 1st (real robot) and 2nd (simulation) datasets differ.

Main finding: the working arm differs. Real episodes do the pick-and-place with the left
arm, simulation episodes with the right arm, so every comparison below uses the arm and
hand that actually move in each episode ('working side', picked by finger motion).

Outputs (reports/real_vs_sim/, not committed):
  summary.csv            per dataset x label: counts, length, fps, working side, grip size
  joint_ranges.csv       working-arm joint values (median, 5th/95th percentile) per dataset
  fig_working_side.png   motion of left vs right arm/hand in each dataset
  fig_grip_curves.png    working-hand grip over normalized time, success vs fail
  fig_joint_ranges.png   working-arm joint distributions, real vs sim
Run from the repo root: python -m experiments.eda_real_vs_sim
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import load_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARM_JOINTS = ("sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r")
FINGERS = ("index", "middle", "ring", "pinky")
COLORS = {"real": "#257de0", "sim": "#f47230"}   # categorical slots 1, 2
TEXT, GRID = "#191919", "#e6e6e6"
N_POINTS = 50


def column(episode, name):
    return np.array([frame[name] for frame in episode.frames])


def motion(episode, side, part):
    names = ([f"state.{side}_{j}" for j in ARM_JOINTS] if part == "arm"
             else [f"state.{side}_hand_{f}" for f in FINGERS])
    return float(sum(np.ptp(column(episode, n)) for n in names))


def working_side(episode):
    """The hand whose fingers move more is the one doing the task."""
    return "l" if motion(episode, "l", "hand") >= motion(episode, "r", "hand") else "r"


def grip(episode, side):
    return np.mean([column(episode, f"state.{side}_hand_{f}") for f in FINGERS], axis=0)


def resample(values, n=N_POINTS):
    return np.interp(np.linspace(0, len(values) - 1, n), np.arange(len(values)), values)


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=9)


def main():
    data = {"real": load_dataset(ROOT / "data"), "sim": load_dataset(ROOT / "data_sim")}
    out = ROOT / "reports/real_vs_sim"
    out.mkdir(parents=True, exist_ok=True)

    rows, side_rows, joint_rows = [], [], []
    for domain, episodes in data.items():
        for e in episodes:
            side = working_side(e)
            t = column(e, "timestamp")
            g = grip(e, side)
            rows.append({"dataset": domain, "label": "success" if e.label else "fail",
                         "working_side": side, "n_frames": len(e.frames),
                         "duration_sec": t[-1] - t[0], "fps": (len(t) - 1) / (t[-1] - t[0]),
                         "grip_max": g.max()})
            for s in "lr":
                side_rows.append({"dataset": domain, "side": s,
                                  "arm": motion(e, s, "arm"), "hand": motion(e, s, "hand")})
    episodes_table = pd.DataFrame(rows)
    summary = episodes_table.groupby(["dataset", "label"]).agg(
        episodes=("n_frames", "size"),
        working_left=("working_side", lambda s: int((s == "l").sum())),
        working_right=("working_side", lambda s: int((s == "r").sum())),
        frames_median=("n_frames", "median"), duration_median_sec=("duration_sec", "median"),
        fps_median=("fps", "median"), grip_max_median=("grip_max", "median")).round(2)
    summary.to_csv(out / "summary.csv")
    print(summary.to_string(), "\n")

    # ---------- working side: arm and hand motion per side
    sides = pd.DataFrame(side_rows).groupby(["dataset", "side"])[["arm", "hand"]].median()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, part, title in zip(axes, ("arm", "hand"), ("Arm joints", "Fingers")):
        x = np.arange(2)
        for k, domain in enumerate(data):
            values = [sides.loc[(domain, s), part] for s in "lr"]
            bars = ax.bar(x + (k - 0.5) * 0.36, values, 0.34, color=COLORS[domain], label=domain)
            ax.bar_label(bars, fmt="%.2f", fontsize=8, color=TEXT, padding=2)
        ax.set_xticks(x, ["left", "right"])
        ax.set_title(f"{title}: total motion range per episode (median)", fontsize=10, color=TEXT)
        style(ax)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_working_side.png", dpi=150)
    plt.close(fig)

    # ---------- grip over normalized time on the working hand
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    grid = np.linspace(0, 1, N_POINTS)
    for ax, (domain, episodes) in zip(axes, data.items()):
        for label, dash in ((1, "-"), (0, "--")):
            curves = np.array([resample(grip(e, working_side(e))) for e in episodes if e.label == label])
            mean = curves.mean(axis=0)
            ax.plot(grid, mean, dash, color=COLORS[domain], linewidth=2,
                    label=f"{'success' if label else 'fail'} (n={len(curves)})")
            ax.fill_between(grid, *np.percentile(curves, [25, 75], axis=0), color=COLORS[domain],
                            alpha=0.12 if label else 0.06, linewidth=0)
        ax.set_title(f"{domain}: grip of the working hand (mean, IQR band)", fontsize=10, color=TEXT)
        ax.set_xlabel("normalized time", fontsize=9, color=TEXT)
        ax.legend(frameon=False, fontsize=8)
        style(ax)
    axes[0].set_ylabel("mean finger value (rad)", fontsize=9, color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "fig_grip_curves.png", dpi=150)
    plt.close(fig)

    # ---------- working-arm joint distributions
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for k, (domain, episodes) in enumerate(data.items()):
        values = []
        for j in ARM_JOINTS:
            v = np.concatenate([column(e, f"state.{working_side(e)}_{j}") for e in episodes])
            values.append(v)
            joint_rows.append({"dataset": domain, "joint": j, "median": np.median(v),
                               "p5": np.percentile(v, 5), "p95": np.percentile(v, 95)})
        positions = np.arange(len(ARM_JOINTS)) + (k - 0.5) * 0.36
        box = ax.boxplot(values, positions=positions, widths=0.3, whis=(5, 95), showfliers=False,
                         patch_artist=True, medianprops={"color": TEXT})
        for patch in box["boxes"]:
            patch.set(facecolor=COLORS[domain], alpha=0.55, edgecolor=COLORS[domain])
        ax.plot([], [], "s", color=COLORS[domain], label=f"{domain} ({'left' if domain == 'real' else 'right'} arm)")
    ax.set_xticks(np.arange(len(ARM_JOINTS)), ARM_JOINTS)
    ax.set_ylabel("angle (rad)", fontsize=9, color=TEXT)
    ax.set_title("Working-arm joint values (box: 25-75%, whiskers: 5-95%)", fontsize=10, color=TEXT)
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig_joint_ranges.png", dpi=150)
    plt.close(fig)
    joints = pd.DataFrame(joint_rows).round(3)
    joints.to_csv(out / "joint_ranges.csv", index=False)
    print(joints.pivot(index="joint", columns="dataset", values="median").to_string())
    print(f"\nOutputs: {out}")


if __name__ == "__main__":
    main()
