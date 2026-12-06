"""Copy CSVs into the demo-day format, for rehearsal.

The 12/4 notice says that demo-day CSVs, real-robot episodes included, use the column
structure of the 2nd dataset (observation.state.*, left_thumb, ...). This writes a folder of
1st- or 2nd-dataset CSVs in that structure without changing any value, so the demo should
give the same result as on the original files.

    python -m experiments.make_test_format --src data --dst rehearsal/real_as_test
    python -m experiments.make_test_format --src data --dst rehearsal/real_swapped --thumb swapped

--thumb semantic (default): thumb_p -> thumb, thumb_y -> thumb_aux (the src.data mapping)
--thumb swapped: the other way round, to check that src.preprocess puts them back.
success/ and fail/ subfolders are kept.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from src.data import SIM_TO_REAL

ARM = ("sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r")
SIM_HAND = ("thumb", "thumb_aux", "index", "middle", "ring", "pinky")
SIM_COLUMNS = tuple(            # column order of the 2nd dataset (= demo-day files)
    f"{prefix}.{name}"
    for prefix in ("observation.state", "action")
    for side, long in (("l", "left"), ("r", "right"))
    for name in [f"{side}_{j}" for j in ARM] + [f"{long}_{h}" for h in SIM_HAND]
) + ("timestamp", "frame_index", "episode_index", "index", "task_index")


def real_to_sim(thumb: str = "semantic") -> dict[str, str]:
    """1st-dataset column name -> 2nd-dataset column name."""
    if thumb not in ("semantic", "swapped"):
        raise ValueError(f"thumb must be 'semantic' or 'swapped', not {thumb!r}")
    mapping = {real: sim for sim, real in SIM_TO_REAL.items()}
    if thumb == "swapped":
        for kind in ("state", "action"):
            for side in ("l", "r"):
                p, y = f"{kind}.{side}_hand_thumb_p", f"{kind}.{side}_hand_thumb_y"
                mapping[p], mapping[y] = mapping[y], mapping[p]
    return mapping


def convert_file(src: Path, dst: Path, mapping: dict[str, str]) -> None:
    """Write one CSV (either dataset's names) with 2nd-dataset names and column order."""
    with Path(src).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    header = [mapping.get(SIM_TO_REAL.get(c, c), SIM_TO_REAL.get(c, c)) for c in rows[0]]
    if sorted(header) != sorted(SIM_COLUMNS):
        raise ValueError(f"{src}: columns do not match the 1st or 2nd dataset")
    order = [header.index(c) for c in SIM_COLUMNS]
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(SIM_COLUMNS)
        writer.writerows([row[i] for i in order] for row in rows[1:])


def convert_folder(src: Path, dst: Path, thumb: str = "semantic") -> int:
    mapping = real_to_sim(thumb)
    files = sorted(Path(src).rglob("*.csv"))
    for path in files:
        convert_file(path, Path(dst) / path.relative_to(src), mapping)
    return len(files)


def main() -> int:
    parser = argparse.ArgumentParser(description="Copy CSVs into the demo-day (2nd dataset) column format.")
    parser.add_argument("--src", type=Path, required=True, help="folder of CSVs (subfolders are kept)")
    parser.add_argument("--dst", type=Path, required=True, help="output folder")
    parser.add_argument("--thumb", choices=["semantic", "swapped"], default="semantic")
    args = parser.parse_args()
    count = convert_folder(args.src, args.dst, args.thumb)
    print(f"{count} files -> {args.dst} (thumb: {args.thumb})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
