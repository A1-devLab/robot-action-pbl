import csv
from pathlib import Path

import pytest

from src.data import EXPECTED_COLUMNS, SIM_TO_REAL, detect_domain, load_dataset, load_folder

ROOT = Path(__file__).resolve().parents[1]
REAL_TO_SIM = {real: sim for sim, real in SIM_TO_REAL.items()}


def write_episode(path, columns, n_frames=5):
    path.parent.mkdir(parents=True, exist_ok=True)
    number = int(path.stem.split("_")[-1])
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for frame in range(n_frames):
            row = []
            for column in columns:
                if column == "episode_index":
                    row.append(number)
                elif column in ("frame_index", "index"):
                    row.append(frame)
                elif column == "timestamp":
                    row.append(frame / 10)
                else:  # each joint gets its own value so a wrong mapping is visible
                    row.append(len(column) + frame / 100)
            writer.writerow(row)


def sim_columns():
    return [REAL_TO_SIM.get(c, c) for c in EXPECTED_COLUMNS]


def test_mapping_covers_every_renamed_column_once():
    renamed = [c for c in EXPECTED_COLUMNS if c in REAL_TO_SIM]
    assert len(set(SIM_TO_REAL.values())) == len(SIM_TO_REAL) == len(renamed) == 38  # 14 arm states + 24 finger states/actions
    assert detect_domain(EXPECTED_COLUMNS) == "real"
    assert detect_domain(sim_columns()) == "sim"
    assert detect_domain(sim_columns()[:-1]) == "unknown"


def test_sim_file_is_read_with_real_column_names(tmp_path):
    write_episode(tmp_path / "fail" / "episode_000001.csv", EXPECTED_COLUMNS)
    write_episode(tmp_path / "success" / "episode_000002.csv", sim_columns())
    real, sim = load_dataset(tmp_path)
    assert (real.domain, sim.domain) == ("real", "sim")
    assert sim.summary["issues"] == "" and set(sim.frames[0]) == set(EXPECTED_COLUMNS)
    # the value written under the sim name ends up under the mapped real name
    assert sim.frames[0]["state.l_hand_index"] == len("observation.state.left_index")
    assert sim.frames[0]["state.l_hand_thumb_p"] == len("observation.state.left_thumb")
    assert sim.frames[0]["action.r_hand_thumb_y"] == len("action.right_thumb_aux")
    assert len(sim.motion_inputs()[0]) == 52


def test_mixed_demo_folder_and_unknown_schema(tmp_path):
    write_episode(tmp_path / "episode_000001.csv", EXPECTED_COLUMNS)
    write_episode(tmp_path / "episode_000002.csv", sim_columns())
    write_episode(tmp_path / "episode_000003.csv", sim_columns()[:-1])
    episodes = load_folder(tmp_path)
    assert [e.domain for e in episodes] == ["real", "sim", "unknown"]
    assert [bool(e.summary["issues"]) for e in episodes] == [False, False, True]


@pytest.mark.skipif(not (ROOT / "data_sim").is_dir(), reason="sim data not present")
def test_provided_sim_dataset_loads():
    episodes = load_dataset(ROOT / "data_sim")
    assert len(episodes) == 43 and {e.domain for e in episodes} == {"sim"}
    assert sum(e.label for e in episodes) == 17
