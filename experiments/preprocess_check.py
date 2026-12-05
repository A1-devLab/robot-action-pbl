"""Check src/preprocess.py on both datasets: do real and sim look alike after it?

For each working-arm joint: median of the real (left) episodes vs the sim episodes
before (raw right arm) and after (mirrored into the left arm). Grip: maximum before and after.
Phase preview: with the grip in 0..1, does src/phases.segment-style detection find a grasp
in every episode? The thresholds are the current ones divided by 1.57 (fully closed on the
real robot): closed > 1.2 / 1.57 = 0.76, open < 0.3 / 1.57 = 0.19. Task 6 decides the final rule.

Outputs (reports/preprocess/): joint_medians.csv, fig_before_after.png
Run from the repo root: python -m experiments.preprocess_check
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import load_dataset  # noqa: E402
from src.preprocess import ARM_JOINTS, grip, seconds, to_working_frame  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLOSED, OPEN = 1.2 / 1.57, 0.3 / 1.57
N_POINTS = 50


def column(episode, name):
    return np.array([row[name] for row in episode.frames])


def has_grasp(g):
    """A closed run (> CLOSED) that starts from and returns to open (< OPEN)."""
    closed = np.where(g > CLOSED)[0]
    return bool(len(closed)) and (g[:closed[0]] < OPEN).any() and (g[closed[-1]:] < OPEN).any()


def main():
    out = ROOT / "reports/preprocess"
    out.mkdir(parents=True, exist_ok=True)
    real = load_dataset(ROOT / "data")
    sim = load_dataset(ROOT / "data_sim")
    real_w = [to_working_frame(e) for e in real]
    sim_w = [to_working_frame(e) for e in sim]

    rows = []
    for j in ARM_JOINTS:
        r = np.concatenate([column(e, f"state.l_{j}") for e in real_w])
        before = np.concatenate([column(e, f"state.r_{j}") for e in sim])
        after = np.concatenate([column(e, f"state.l_{j}") for e in sim_w])
        rows.append({"joint": j, "real_left": np.median(r), "sim_raw_right": np.median(before),
                     "sim_after": np.median(after),
                     "gap_before": abs(np.median(before) - np.median(r)),
                     "gap_after": abs(np.median(after) - np.median(r))})
    table = pd.DataFrame(rows).round(3)
    table.to_csv(out / "joint_medians.csv", index=False)

    grip_rows = pd.DataFrame(
        [{"dataset": d, "label": e.label, "grip_max_raw": w.summary["grip_max"],
          "fps": w.summary["fps"], "grasp_found": has_grasp(grip(w, "l")), "start_level": grip(w, "l")[0]}
         for d, eps, ws in (("real", real, real_w), ("sim", sim, sim_w)) for e, w in zip(eps, ws)])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    x = np.arange(len(ARM_JOINTS))
    axes[0].bar(x - 0.27, table.real_left, 0.27, label="real (left)")
    axes[0].bar(x, table.sim_raw_right, 0.27, label="sim raw (right)")
    axes[0].bar(x + 0.27, table.sim_after, 0.27, label="sim after mirroring")
    axes[0].set_xticks(x, ARM_JOINTS)
    axes[0].set_title("working-arm joint medians (rad)")
    axes[0].legend(fontsize=8)
    for ax, eps, ws, name in ((axes[1], real, real_w, "real"), (axes[2], sim, sim_w, "sim")):
        for e, w in zip(eps, ws):
            t = seconds(e) / seconds(e)[-1]
            side = w.summary["working_side"]
            ax.plot(t, grip(e, side), color="0.75", lw=0.7)
            ax.plot(t, grip(w, "l"), color="tab:blue", lw=0.7, alpha=0.6)
        ax.axhline(CLOSED, color="tab:red", ls="--", lw=0.8)
        ax.axhline(OPEN, color="tab:red", ls=":", lw=0.8)
        ax.set_title(f"{name}: grip raw (grey) vs 0-1 ratio (blue)")
        ax.set_xlabel("time (0-1 of episode)")
    fig.tight_layout()
    fig.savefig(out / "fig_before_after.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    pd.set_option("display.width", 160)
    print(table.to_string(index=False))
    print("\n", grip_rows.groupby("dataset").agg(
        n=("label", "size"), fps=("fps", "median"), grip_max_min=("grip_max_raw", "min"),
        grip_max_max=("grip_max_raw", "max"), grasp_found=("grasp_found", "sum"), start_level_max=("start_level", "max")).round(2).to_string())


if __name__ == "__main__":
    main()
