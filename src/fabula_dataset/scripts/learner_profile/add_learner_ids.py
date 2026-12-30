"""Add a learner_id to every profile in a learner profiles JSONL file.

Profiles without an id get the next integer, counting up from 1 in file order. Profiles that
already have one keep it, and new ids continue after the highest existing id, so running this
again on the same file (or after appending profiles) never renumbers anyone.

The file is updated in place unless --out is given.

Example:
  python -m fabula_dataset.scripts.learner_profile.add_learner_ids output/controlled-learners.jsonl
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from fabula_dataset.types import LearnerRecord
from fabula_dataset.utils import save_jsonl


def add_ids(rows: list[dict]) -> tuple[list[LearnerRecord], int]:
    """Records for `rows` (in the same order) and the number of ids that were added."""
    existing = [row["learner_id"] for row in rows if row.get("learner_id") is not None]
    duplicates = sorted(i for i, n in Counter(existing).items() if n > 1)
    if duplicates:
        raise ValueError(f"duplicate learner_ids already in the file: {duplicates[:10]}")

    next_id = max(existing, default=0) + 1
    records, added = [], 0
    for row in rows:
        if row.get("learner_id") is None:
            row = {**row, "learner_id": next_id}
            next_id += 1
            added += 1
        records.append(LearnerRecord.model_validate(row))
    return records, added


def read_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                sys.exit(f"{path}:{line_number}: invalid JSON ({e})")
    return rows


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("learners", type=Path, help="Learner profiles JSONL")
    parser.add_argument(
        "--out", type=Path, help="Write here instead of updating the input file in place"
    )
    args = parser.parse_args()

    rows = read_rows(args.learners)
    if not rows:
        sys.exit(f"{args.learners} has no profiles.")
    try:
        records, added = add_ids(rows)
    except ValueError as e:  # includes pydantic ValidationError
        sys.exit(f"{args.learners}: {e}")

    out = args.out or args.learners
    if added == 0 and out == args.learners:
        print(f"All {len(records)} profiles in {out} already have a learner_id; nothing to do.")
        return

    # Write to a temporary file first so an interrupted run cannot truncate the input.
    tmp = out.with_name(out.name + ".tmp")
    save_jsonl(records, tmp)
    tmp.replace(out)
    ids = [r.learner_id for r in records]
    print(
        f"{len(records)} profiles ({added} new ids, learner_id {min(ids)}-{max(ids)}) "
        f"written to {out}"
    )


if __name__ == "__main__":
    main()
