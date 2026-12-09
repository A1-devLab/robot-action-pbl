"""Demo robustness to the operator's arm and the recording rate (notice 12/8).

The notice: real came from a left-arm operator and sim from a right-arm one in the given data,
but test data is "future" data and may not follow that pattern. This check rewrites the
provided episodes and runs the demo pipeline (src.demo, v3) on them, written in the demo-day
(sim) column format:
  - arm swap: left and right columns exchanged, roll/yaw joints (src.preprocess.MIRRORED)
    sign-flipped = the same motion done by the other arm
  - resample: linear interpolation to 10 fps (frame rate is one of the environment cues)
For every case it reports the detected environment and whether the score, decision and
cluster equal those of the original episode.
Outputs: reports/arm_swap_check/ (not committed). Run: python -m experiments.arm_swap_check
"""

from __future__ import annotations

import csv
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import SIM_TO_REAL, load_dataset, load_folder
from src.demo import build_pipeline, run
from src.preprocess import MIRRORED, working_side

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/arm_swap_check"
REAL_TO_SIM = {real: sim for sim, real in SIM_TO_REAL.items()}
INTEGER = ("episode_index", "frame_index", "index")


def swap_arm(episode):
    frames = []
    for row in episode.frames:
        new = dict(row)
        for column, value in row.items():
            for kind in ("state.", "action."):
                for a, b in (("l_", "r_"), ("r_", "l_")):
                    if column.startswith(kind + a):
                        tail = column[len(kind) + 2:]
                        new[kind + b + tail] = -value if tail in MIRRORED else value
        frames.append(new)
    return replace(episode, frames=frames)


def resample(episode, fps):
    t = np.array([f["timestamp"] for f in episode.frames])
    grid = np.arange(t[0], t[-1] + 1e-9, 1.0 / fps)
    columns = list(episode.frames[0])
    series = {c: np.array([f[c] for f in episode.frames]) for c in columns}
    frames = []
    for k, g in enumerate(grid):
        row = {c: float(np.interp(g, t, series[c])) for c in columns}
        row.update(timestamp=float(g), frame_index=k, index=k)
        frames.append(row)
    return replace(episode, frames=frames)


def write_demo_format(episodes, folder: Path):
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    columns = list(episodes[0].frames[0])
    for e in episodes:
        with (folder / f"{e.episode_id}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([REAL_TO_SIM.get(c, c) for c in columns])
            for row in e.frames:
                writer.writerow([int(row[c]) if c in INTEGER else row[c] for c in columns])


def main() -> int:
    real, sim = load_dataset(ROOT / "data"), load_dataset(ROOT / "data_sim")
    pipeline = build_pipeline("v3")
    cases = {
        "real, right arm": ([swap_arm(e) for e in real], "real", real),
        "sim, left arm": ([swap_arm(e) for e in sim], "sim", sim),
        "real, left arm, 10 fps": ([resample(e, 10) for e in real], "real", real),
        "real, right arm, 10 fps": ([resample(swap_arm(e), 10) for e in real], "real", real),
    }
    rows = []
    for name, (episodes, truth, original) in cases.items():
        folder = OUT / "csv" / name.replace(", ", "_").replace(" ", "_")
        write_demo_format(episodes, folder)
        reference = run(original, pipeline).set_index("episode_id")
        got = run(load_folder(folder), pipeline).set_index("episode_id").loc[reference.index]
        y = np.array([e.label for e in original])
        diff = np.abs(got.score - reference.score)
        rows.append({
            "case": name, "n": len(episodes),
            "working arm found": "/".join(f"{k}:{v}" for k, v in
                                          pd.Series([working_side(e) for e in episodes]).value_counts().items()),
            "environment correct": f"{int((got.environment == truth).sum())}/{len(episodes)}",
            "same score (|diff| < 0.05)": f"{int((diff < 0.05).sum())}/{len(episodes)}",
            "max |score diff|": round(float(diff.max()), 2),
            "same decision": f"{int((got.prediction == reference.prediction).sum())}/{len(episodes)}",
            "same cluster": f"{int((got.cluster == reference.cluster).sum())}/{len(episodes)}",
            "accuracy original": round(float(((reference.score >= 50) == y).mean()), 3),
            "accuracy this case": round(float(((got.score >= 50) == y).mean()), 3),
        })
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table.to_string(index=False))
    print(f"\nOutputs: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
