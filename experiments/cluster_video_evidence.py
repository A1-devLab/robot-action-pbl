"""Evidence for the v3 cluster names (task 3): raw-unit numbers per cluster + video frames.

Clusters: src.cluster_v3.SharedClusterer on the (carry, release) sub-scores of the demo score
model (reports/score_v3/params.json), fitted on all 91 episodes - the same clusters the demo
prints. Labels are only used to report success rates.

1. cluster_evidence.csv (no videos needed): per environment and cluster, the medians of the
   four inputs behind the two axes, in their own units, so the names can be checked:
     carry   delta_hold_l_sh_r  shoulder roll change while holding (rad, smaller = steadier)
             rev_elp_hold       elbow-pitch direction changes while holding (count)
     release lower_amount       how far the arm came down before the hand opened (rad)
             pose_release_l_el_p  elbow pitch when the hand starts opening (rad)
   "released from higher up" should show a smaller lower_amount than "lowered before
   release" in BOTH environments; "hesitant carry" more direction changes.
2. cluster_examples_<env>.jpg (videos needed): for every cluster, the episodes closest to
   the centre (closest success and closest fail) around the release: 0.5 s before, hand
   starts opening, +0.3 s, +1.0 s, end. Videos are evidence only, never a model input.

Each video has one frame per CSV row (real 30 fps, sim about 9.3 fps). Phases are found on
the prepared 30 fps series (src.preprocess.prepare) and mapped back to the original rows by
timestamp. Videos are not in the repository; pass the folders that hold episode_XXXXXX.mp4
(subfolders such as success/ and fail/ are searched):

    pip install opencv-python-headless          # only needed for the frames
    python -m experiments.cluster_video_evidence --sim-video-dir <2nd dataset>/video --real-video-dir <1st dataset videos>
    python -m experiments.cluster_video_evidence  # numbers only
Outputs: reports/cluster_evidence/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.cluster_v3 import AXES, NAMES, SharedClusterer
from src.data import load_dataset
from src.phases import segment
from src.preprocess import environment, prepare
from src.score_shared import candidate_inputs, load as load_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/cluster_evidence"
EVIDENCE = ("delta_hold_l_sh_r", "rev_elp_hold", "lower_amount", "pose_release_l_el_p")
# y0, y1, x0, x1 of the 640x360 frame around the box: the real robot works with the left
# hand (image left/centre), the simulated one with the right hand.
CROP = {"real": (40, 320, 150, 530), "sim": (130, 360, 160, 560)}
OFFSETS = [(-0.5, "0.5 s before opening"), (0.0, "hand starts opening"), (0.3, "+0.3 s"), (1.0, "+1.0 s"),
           (None, "end")]


def clusters():
    episodes = load_dataset(ROOT / "data") + load_dataset(ROOT / "data_sim")
    env = np.array([environment(e) for e in episodes])
    F = pd.DataFrame([candidate_inputs(e) for e in episodes])
    Z = load_score().group_z(F, env)
    model = SharedClusterer().fit(Z)
    return episodes, env, F, Z, model, model.predict(Z)


def evidence_table(episodes, env, F, cluster) -> pd.DataFrame:
    y = np.array([e.label for e in episodes])
    rows = []
    for name in ("real", "sim"):
        for k in sorted(NAMES):
            m = (env == name) & (cluster == k)
            rows.append({"environment": name, "cluster": k, "name": NAMES[k], "n": int(m.sum()),
                         "success_rate": y[m].mean() if m.any() else np.nan,
                         **{f"median_{c}": F.loc[m, c].median() for c in EVIDENCE}})
    return pd.DataFrame(rows).round(3)


def release_rows(episode) -> list[int]:
    """Original CSV rows (= video frames) at the OFFSETS around the start of the release."""
    p = segment(prepare(episode))
    t = np.array([f["timestamp"] for f in episode.frames])
    t_open = t[0] + p.open_start / 30.0
    rows = []
    for offset, _ in OFFSETS:
        target = t[-1] if offset is None else t_open + offset
        rows.append(int(np.clip(np.abs(t - target).argmin(), 0, len(t) - 1)))
    return rows


def find_videos(folder: Path | None) -> dict[str, Path]:
    return {} if folder is None else {p.stem: p for p in folder.rglob("episode_*.mp4")}


def strip(cv2, video: Path, episode, name: str, title: str) -> np.ndarray:
    idx = release_rows(episode)
    cap, frames, i = cv2.VideoCapture(str(video)), {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i in idx:
            frames[i] = frame
        i += 1
    cap.release()
    y0, y1, x0, x1 = CROP[name]
    tiles = []
    for (_, label), j in zip(OFFSETS, idx):
        frame = frames.get(j, frames[max(frames)] if frames else np.zeros((360, 640, 3), np.uint8))
        tile = cv2.resize(frame[y0:y1, x0:x1], (304, 224), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (303, 18), (0, 0, 0), -1)
        cv2.putText(tile, f"{label}  f{j}", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        tiles.append(tile)
    band = np.full((30, 304 * len(tiles), 3), 255, np.uint8)
    cv2.putText(band, title, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    return np.vstack([band, np.hstack(tiles)])


def examples(cv2, episodes, env, Z, model, cluster, name, videos) -> list[str]:
    """Closest success and closest fail to each centre, within one environment."""
    blocks, picked = [], []
    for k in sorted(NAMES):
        members = np.where((env == name) & (cluster == k))[0]
        dist = ((Z.iloc[members][list(AXES)] - model.centres_.loc[k, list(AXES)]) ** 2).sum(axis=1)
        order = members[np.argsort(dist.to_numpy())]
        rate = np.mean([episodes[i].label for i in members])
        for label in (1, 0):
            same = [i for i in order if episodes[i].label == label and episodes[i].episode_id in videos]
            if not same:
                continue
            e = episodes[same[0]]
            picked.append(f"{name} C{k} {e.episode_id} {'success' if label else 'fail'}")
            title = (f"{name} C{k} {NAMES[k]} (n={len(members)}, success {rate:.0%}) - "
                     f"{e.episode_id[-3:]} {'success' if label else 'fail'}")
            blocks.append(strip(cv2, videos[e.episode_id], e, name, title))
    if blocks:
        cv2.imwrite(str(OUT / f"cluster_examples_{name}.jpg"), np.vstack(blocks), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return picked


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--real-video-dir", type=Path, default=None)
    parser.add_argument("--sim-video-dir", type=Path, default=None)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    episodes, env, F, Z, model, cluster = clusters()
    table = evidence_table(episodes, env, F, cluster)
    table.to_csv(OUT / "cluster_evidence.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False))

    folders = {"real": args.real_video_dir, "sim": args.sim_video_dir}
    if any(folders.values()):
        try:
            import cv2
        except ImportError:
            raise SystemExit("Video frames need OpenCV: pip install opencv-python-headless")
        for name, folder in folders.items():
            videos = find_videos(folder)
            if folder is not None and not videos:
                print(f"WARNING: no episode_*.mp4 under {folder}")
            if videos:
                for line in examples(cv2, episodes, env, Z, model, cluster, name, videos):
                    print("  example:", line)
    print(f"\nOutputs: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
