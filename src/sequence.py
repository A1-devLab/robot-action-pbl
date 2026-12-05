"""Sequence inputs for the LSTM (task 4), the same for real-robot and simulation episodes.

Each episode goes through src.preprocess.prepare(grip_ratio=True):
working arm -> 'l' (sim: right arm mirrored, wrist yaw sign fixed), grip as a 0..1 ratio of
the held level, 30 fps time grid. Then every channel is stretched to n_points on normalized
time 0..1 (np.interp), giving an array shaped (episode, step, channel) like PR #7's
to_sequences().

Default channels: the 7 working-arm joint states + grip ratio (8 channels, the same count as
PR #7). The thumb is left out by default because the sim -> real thumb mapping is uncertain
(src/data.py); pass channels=CHANNELS_WITH_THUMB to include it.

Not done here on purpose: standardization (must be fitted on training folds only, inside
the model) and augmentation. The episode length that 0..1 stretching throws away is kept in
the metadata (duration_s) and can be fed separately.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Episode
from .preprocess import ARM_JOINTS, grip, prepare

CHANNELS = tuple(f"l_{j}" for j in ARM_JOINTS) + ("grip",)
CHANNELS_WITH_THUMB = CHANNELS + ("l_hand_thumb_y", "l_hand_thumb_p")


def _channel(episode: Episode, name: str) -> np.ndarray:
    if name == "grip":
        return grip(episode, "l")
    return np.array([row[f"state.{name}"] for row in episode.frames], dtype=float)


def sequence(episode: Episode, n_points: int = 40, channels: tuple[str, ...] = CHANNELS) -> np.ndarray:
    """(n_points, len(channels)) array of one episode on normalized time 0..1."""
    p = prepare(episode, grip_ratio=True)
    x_old = np.linspace(0, 1, len(p.frames))
    x_new = np.linspace(0, 1, n_points)
    return np.stack([np.interp(x_new, x_old, _channel(p, c)) for c in channels], axis=1)


def build_sequences(episodes: list[Episode], n_points: int = 40,
                    channels: tuple[str, ...] = CHANNELS) -> tuple[np.ndarray, pd.DataFrame]:
    """X shaped (episode, n_points, channel) and one metadata row per episode."""
    X, rows = [], []
    for e in episodes:
        X.append(sequence(e, n_points, channels))
        p = prepare(e, grip_ratio=True)
        rows.append({"episode_id": e.episode_id, "label": e.label,
                     "environment": p.summary["environment"], "working_side": p.summary["working_side"],
                     "duration_s": float(p.frames[-1]["timestamp"] - p.frames[0]["timestamp"]),
                     "grip_max_raw": p.summary["grip_max"]})
    return np.stack(X), pd.DataFrame(rows)
