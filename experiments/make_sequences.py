"""Build the LSTM input arrays (task 4) for real (data/) + sim (data_sim/) episodes.

Outputs (reports/sequences/):
  sequences_40.npz   X (91, 40, 8) float, y (91,), episode_id, environment, channels
  sequences_20.npz   same with 20 steps
  metadata.csv       episode_id, label, environment, working_side, duration_s, grip_max_raw
  fig_channels.png   mean +- std of every channel, real vs sim, after preprocessing
Run from the repo root: python -m experiments.make_sequences
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.data import load_dataset  # noqa: E402
from src.sequence import CHANNELS, build_sequences  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT / "reports/sequences"
    out.mkdir(parents=True, exist_ok=True)
    episodes = load_dataset(ROOT / "data") + load_dataset(ROOT / "data_sim")
    for n in (40, 20):
        X, meta = build_sequences(episodes, n)
        np.savez_compressed(out / f"sequences_{n}.npz", X=X, y=meta["label"].to_numpy(),
                            episode_id=meta["episode_id"].to_numpy(), environment=meta["environment"].to_numpy(),
                            channels=np.array(CHANNELS))
        print(f"sequences_{n}.npz: X {X.shape}, real {int((meta.environment == 'real').sum())}, "
              f"sim {int((meta.environment == 'sim').sum())}")
    meta.round(4).to_csv(out / "metadata.csv", index=False)

    X, meta = build_sequences(episodes, 40)
    t = np.linspace(0, 1, X.shape[1])
    fig, axes = plt.subplots(2, 4, figsize=(15, 6), sharex=True)
    for k, (ax, name) in enumerate(zip(axes.ravel(), CHANNELS)):
        for env, color in (("real", "#257de0"), ("sim", "#f47230")):
            m = (meta.environment == env).to_numpy()
            mu, sd = X[m, :, k].mean(0), X[m, :, k].std(0)
            ax.plot(t, mu, color=color, label=env)
            ax.fill_between(t, mu - sd, mu + sd, color=color, alpha=0.2)
        ax.set_title(name, fontsize=10)
    axes[0, 0].legend()
    for ax in axes[1]:
        ax.set_xlabel("normalized time")
    fig.suptitle("LSTM input channels after preprocessing (mean +- std): working arm as left, grip 0..1")
    fig.tight_layout()
    fig.savefig(out / "fig_channels.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
