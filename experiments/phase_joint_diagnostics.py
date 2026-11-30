"""POST-HOC diagnostics: WHY did the phase-aligned MAIN model lose to the whole-episode control?
These are explanations, not candidates for the final model (choosing among them after seeing
results would be optimistic).

  d1  whole-episode control, but cut at the end of the release (retract removed)
      -> does the control win because it sees the retract phase (after the bottle is released)?
  d2  MAIN inputs + phase durations t_reach, t_hold
      -> does phase stretching hurt because it throws away how long each phase took?
  d3  whole-episode channels, reach phase only    d4  grasp start .. release end only
      -> which part of the episode carries the control's information?

Run from the repo root: python -m experiments.phase_joint_diagnostics
"""

import numpy as np
import pandas as pd

from experiments.phase_joint_experiment import OUT, ROOT, HOLD_JOINTS, episode_blocks, logistic, resample
from src.data import load_dataset
from src.phases import grip_signal, segment, state_series
from experiments.fourth_model_score_classifier import protocol_a, protocol_b, sklearn_model


def whole(e, n=40, cut_retract=False):
    end = segment(e).open_end + 1 if cut_retract else None
    chans = [state_series(e, j) for j in HOLD_JOINTS] + [grip_signal(e), state_series(e, "l_hand_thumb_y")]
    return np.concatenate([resample(c[:end], n) for c in chans])


def piece(e, a, b, n=40):
    """Same channels as whole(), only frames a..b stretched to n points."""
    chans = [state_series(e, j) for j in HOLD_JOINTS] + [grip_signal(e), state_series(e, "l_hand_thumb_y")]
    return np.concatenate([resample(c[a:b], n) for c in chans])


def main():
    episodes = load_dataset(ROOT / "data")
    y = np.array([e.label for e in episodes])
    number = np.array([int(e.episode_id.split("_")[1]) for e in episodes])
    blocks = [episode_blocks(e) for e in episodes]
    HRG = np.hstack([np.array([b[0].ravel() for b in blocks]), np.array([b[1].ravel() for b in blocks]),
                     np.array([b[2] for b in blocks])])
    dur = np.array([[segment(e).seconds()["reach"], segment(e).seconds()["hold"]] for e in episodes])
    models = {
        "control: whole episode (with retract)": np.array([whole(e) for e in episodes]),
        "d1: whole episode, retract cut off": np.array([whole(e, cut_retract=True) for e in episodes]),
        "MAIN phase-aligned H+R+G": HRG,
        "d2: MAIN + t_reach, t_hold": np.hstack([HRG, dur]),
        "d3: reach phase only (start..grasp start)": np.array([piece(e, 0, segment(e).close_start + 1) for e in episodes]),
        "d4: grasp start..release end (no reach/retract)": np.array(
            [piece(e, segment(e).close_start, segment(e).open_end + 1) for e in episodes]),
    }
    rows = []
    for name, X in models.items():
        fp = sklearn_model(logistic(), X)
        a, _, _ = protocol_a(fp, y)
        b = protocol_b(fp, y, number)
        rows.append({"model": name, "A_acc": a["accuracy_mean"], "A_auc": a["roc_auc_mean"],
                     "B_acc": b["accuracy"], "B_auc": b["roc_auc"]})
    t = pd.DataFrame(rows).round(3)
    t.to_csv(OUT / "diagnostics_results.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
