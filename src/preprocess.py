"""Shared preprocessing so real-robot and simulation episodes look alike.

In the provided data the real robot does the task with the LEFT arm at 30 fps and the
simulation with the RIGHT arm at about 9.4 fps; sim finger states stop at 0.5-1.1 instead
of about 1.57 because the fingers hit the bottle. The test data is future data and may use
either arm in either environment (notice), so the arm is never used to tell the
environment: it is found per episode (step 1) and mirrored. Every later step (phase
segmentation, features, score, LSTM input) is written for one arm, so each episode is
brought into one "working frame":

  0. environment    'real' or 'sim', told from the data, not from the column names:
                    demo-day CSVs all use the sim column format, including episodes
                    recorded on the real robot. Two cues: finger state (real: equals the
                    command; sim: stops on the object) and frame rate (real 30 / sim about
                    9.4 fps). Both agree on the 91 provided episodes. When they disagree
                    the finger state decides, because it is physical contact behaviour
                    while the frame rate is only a recording setting (e.g. real data
                    resampled to 10 fps stays 'real'). Which arm works is NOT a cue.
                    The simulator's wrist yaw has the opposite sign convention: in the same
                    rest pose (frame 0) the LEFT wr_y is +0.67 on the real robot but -0.53 in
                    sim (action +0.65 / -0.44), so sim wr_y is negated first. Other joints
                    differ in value (e.g. wr_p -0.57 / +0.16) but not clearly in sign, so
                    they are left as they are.
  1. working side   the hand whose four fingers move more is the one doing the task
  1b. thumb roles   demo-day files rename real thumb_p / thumb_y to sim thumb / thumb_aux,
                    and which goes where is not documented. Just before a grasp (0.6-0.1 s
                    before the working hand starts to close) the thumb is spread but not
                    bent, so the command under thumb_y is the larger one: by at least
                    0.87 rad in all 48 real and 0.69 rad in all 43 sim episodes. If the
                    value under thumb_p is larger by more than 0.3 rad, the two columns
                    arrived in each other's place and are swapped back (both hands).
  2. mirror        if that is the right arm, left and right are swapped and the roll / yaw
                    joints change sign (the right arm is a mirror image of the left one);
                    pitch joints keep their sign. Evidence: at frame 0 both arms rest in
                    the same neutral pose, and on the real robot
                    sh_r +0.28 / -0.45, sh_y -0.28 / +0.17, wr_y +0.67 / -0.92,
                    wr_r +0.12 / -0.10 (left / right medians) have opposite signs, while
                    sh_p -0.32 / -0.33, el_p -1.06 / -1.15, wr_p -0.57 / -0.37 do not.
  3. grip ratio     the working hand's finger values are divided by the 90th percentile of
                    the episode's grip g = mean of 4 fingers, so the held level is about 1
                    and the open level about 0 in both datasets. Not the maximum: a few sim
                    episodes have a short spike (up to 1.1) above the held level, and dividing
                    by it pushed the held level of 4 sim episodes down to 0.56-0.75. The hand
                    is closed for at least 13% of every episode, so the top 10% is the held
                    level (held level after scaling: 0.95-1.36 over all 91 episodes).
                    The raw maximum is kept in summary["grip_max"] because it is not just
                    scale: sim fingers stop where they touch the bottle (the command always
                    reaches about 1.57), so a high maximum can mean a poor contact.
  4. seconds        seconds(episode) gives time from the first frame. prepare() also
                    resamples every episode onto a 30 fps time grid (linear interpolation),
                    so the frame-based constants of the existing features (6 frames = 0.2 s,
                    velocity * 30, ...) mean the same time in both datasets. Real episodes are
                    already exactly 30 fps and come out unchanged. Interpolation adds no
                    information: sim motion details shorter than about 0.1 s are not there.

prepare(episode) = steps 0-2 (+3 if grip_ratio=True) + 30 fps resampling; it is what the
demo, score and features call. It keeps raw finger values by default (grip_ratio=False)
because the score statistics were fitted on raw thumb values; src/phases.py turns the
grip into a 0..1 ratio itself. The LSTM input uses grip_ratio=True.

Thumb channels are mirrored and scaled like the other fingers. Step 1b fixes which column
is which; how comparable real and sim thumb motion is remains uncertain (see src/data.py),
so treat them with care across datasets.
The input episode is not modified; a new Episode is returned.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .data import Episode

ARM_JOINTS = ("sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r")
MIRRORED = frozenset({"sh_r", "sh_y", "wr_y", "wr_r"})   # roll / yaw joints change sign
SIM_NEGATED = frozenset({"wr_y"})                        # simulator sign convention
SIM_FPS_BELOW = 20.0                                     # real 30 fps, sim about 9.4 fps
FINGER_STATE_GAP = 0.1                                   # rad; real finger state = command
THUMB_SWAP_MARGIN = 0.3                                  # rad; see thumb_roles_swapped()
GRIP_PERCENTILE = 90                                     # grip value treated as "held"
TARGET_FPS = 30.0                                        # common time grid (real robot rate)
FINGERS = ("index", "middle", "ring", "pinky")
HAND = FINGERS + ("thumb_y", "thumb_p")
KINDS = ("state", "action")


def _series(episode: Episode, column: str) -> np.ndarray:
    return np.array([row[column] for row in episode.frames], dtype=float)


def grip(episode: Episode, side: str, kind: str = "state") -> np.ndarray:
    """Mean of the four finger joints of one hand ('l' or 'r') over time."""
    return np.mean([_series(episode, f"{kind}.{side}_hand_{f}") for f in FINGERS], axis=0)


def working_side(episode: Episode) -> str:
    """'l' or 'r': the hand whose four fingers move more (sum of max - min) does the task."""
    def motion(side):
        return sum(np.ptp(_series(episode, f"state.{side}_hand_{f}")) for f in FINGERS)
    return "l" if motion("l") >= motion("r") else "r"


def seconds(episode: Episode) -> np.ndarray:
    """Time of each frame in seconds from the first frame."""
    t = _series(episode, "timestamp")
    return t - t[0]


def frame_rate(episode: Episode) -> float:
    t = seconds(episode)
    return float((len(t) - 1) / t[-1]) if t[-1] > 0 else float("nan")


def finger_state_follows_command(episode: Episode, side: str) -> bool:
    """True if the finger state equals the command while the hand is closed (real robot).
    Sim fingers stop on the object (state 0.5-1.1 rad while the command is about 1.57).
    A hand whose command never closes cannot tell and counts as True."""
    command, state = grip(episode, side, "action"), grip(episode, side, "state")
    closed = command > 0.5 * max(float(command.max()), 1e-9)
    if not closed.any():
        return True
    return bool(np.median(np.abs(command - state)[closed]) < FINGER_STATE_GAP)


def environment_votes(episode: Episode, side: str | None = None) -> dict[str, str]:
    """Two cues, each 'real' or 'sim' (the column format does not tell). `side` is only
    where to read the fingers; the working arm itself is not a cue (either arm may work
    in either environment)."""
    side = working_side(episode) if side is None else side
    return {
        "finger_state": "real" if finger_state_follows_command(episode, side) else "sim",
        "frame_rate": "sim" if frame_rate(episode) < SIM_FPS_BELOW else "real",
    }


def majority(votes: dict[str, str]) -> str:
    """The cues' answer when they agree; otherwise the finger state (physical contact)."""
    values = set(votes.values())
    return values.pop() if len(values) == 1 else votes["finger_state"]


def environment(episode: Episode) -> str:
    """'sim' or 'real' from environment_votes() (see majority())."""
    return majority(environment_votes(episode))


def thumb_roles_swapped(episode: Episode, side: str, margin: float = THUMB_SWAP_MARGIN) -> bool:
    """True if hand_thumb_p and hand_thumb_y hold each other's values (step 1b).

    Compares the commands 0.6-0.1 s before the working hand starts to close (the command,
    because sim finger states stop on the object). False when it cannot tell (no grasp)."""
    closure = grip(episode, side, "action")
    peak = float(closure.max())
    if peak < 0.6:
        return False
    onset = int(np.argmax(closure > 0.5 * peak))
    t = seconds(episode)
    window = (t >= t[onset] - 0.6) & (t <= t[onset] - 0.1)
    if window.sum() < 2:
        window = np.arange(len(t)) < onset
    if not window.any():
        return False
    bend = float(np.median(_series(episode, f"action.{side}_hand_thumb_p")[window]))
    spread = float(np.median(_series(episode, f"action.{side}_hand_thumb_y")[window]))
    return bend - spread > margin


def swap_thumb_columns(episode: Episode) -> Episode:
    """Copy with hand_thumb_p and hand_thumb_y exchanged on both hands (state and action)."""
    pairs = [(f"{k}.{s}_hand_thumb_p", f"{k}.{s}_hand_thumb_y") for k in KINDS for s in ("l", "r")]
    frames = []
    for row in episode.frames:
        new = dict(row)
        for p, y in pairs:
            new[p], new[y] = row[y], row[p]
        frames.append(new)
    return replace(episode, frames=frames)


def _column_map(side: str, env: str) -> dict[str, tuple[str, float]]:
    """new column -> (source column, sign) so that the working arm ends up as 'l'."""
    other = {"l": "r", "r": "l"}
    mapping = {}
    for kind in KINDS:
        for new_side in ("l", "r"):
            src_side = new_side if side == "l" else other[new_side]
            for j in ARM_JOINTS:
                sign = -1.0 if side == "r" and j in MIRRORED else 1.0
                if env == "sim" and j in SIM_NEGATED:
                    sign = -sign
                mapping[f"{kind}.{new_side}_{j}"] = (f"{kind}.{src_side}_{j}", sign)
            for h in HAND:
                mapping[f"{kind}.{new_side}_hand_{h}"] = (f"{kind}.{src_side}_hand_{h}", 1.0)
    return mapping


def to_working_frame(episode: Episode, grip_ratio: bool = True) -> Episode:
    """Return a copy where the working arm/hand is 'l', the thumb columns are the right way
    round and (optionally) the grip runs 0..1."""
    if episode.summary["issues"]:
        raise ValueError(f"Invalid episode {episode.episode_id}: {episode.summary['issues']}")
    side = working_side(episode)
    swapped = thumb_roles_swapped(episode, side)
    if swapped:
        episode = swap_thumb_columns(episode)
    votes = environment_votes(episode, side)
    env = majority(votes)
    mapping = _column_map(side, env)
    frames = []
    for row in episode.frames:
        new = dict(row)
        for column, (source, sign) in mapping.items():
            new[column] = sign * row[source]
        frames.append(new)
    out = replace(episode, frames=frames, summary=dict(episode.summary))

    scale = {}
    for kind in KINDS:
        g = grip(out, "l", kind)
        held = float(np.percentile(g, GRIP_PERCENTILE))
        scale[kind] = held if grip_ratio and held > 0 else 1.0
        out.summary[f"grip_max_{kind}"] = float(g.max())
        out.summary[f"grip_scale_{kind}"] = scale[kind]
    if grip_ratio:
        for row in frames:
            for kind in KINDS:
                for h in HAND:
                    row[f"{kind}.l_hand_{h}"] /= scale[kind]
    out.summary.update({
        "working_side": side,
        "environment": env,
        "environment_votes": votes,
        "thumb_swapped": swapped,
        "grip_max": out.summary["grip_max_state"],
        "grip_ratio": grip_ratio,
        "fps": frame_rate(episode),
    })
    return out


def resample(episode: Episode, fps: float = TARGET_FPS) -> Episode:
    """Copy of the episode on a uniform time grid at `fps` (linear interpolation of every
    value column; frame_index / index renumbered). Returned unchanged if already at `fps`."""
    t = seconds(episode)
    n = int(np.floor(t[-1] * fps + 1e-6)) + 1
    grid = np.arange(n) / fps
    if len(t) == n and np.allclose(t, grid, atol=1e-4):
        return episode
    t0 = episode.frames[0]["timestamp"]
    columns = [c for c in episode.frames[0] if c not in ("episode_index", "frame_index", "index", "timestamp")]
    values = {c: np.interp(grid, t, _series(episode, c)) for c in columns}
    base = {k: episode.frames[0][k] for k in ("episode_index", "task_index") if k in episode.frames[0]}
    frames = [{**base, "frame_index": float(i), "index": float(i), "timestamp": float(t0 + grid[i]),
               **{c: float(values[c][i]) for c in columns}} for i in range(n)]
    summary = dict(episode.summary, n_frames=n, resampled_fps=fps)
    return replace(episode, frames=frames, summary=summary)


def prepare(episode: Episode, grip_ratio: bool = False) -> Episode:
    """Working frame (left = working arm, sim wrist yaw fixed) on a 30 fps grid.
    Calling it again on its own output returns that output unchanged."""
    if episode.summary.get("prepared"):
        return episode
    out = resample(to_working_frame(episode, grip_ratio=grip_ratio))
    if out is not episode:
        out = replace(out, summary=dict(out.summary))
    out.summary["prepared"] = True
    return out
