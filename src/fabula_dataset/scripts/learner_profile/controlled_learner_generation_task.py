"""Generate learner profiles for every combination of nationality, age and gender.

Each combination is one `generate_profiles` call with those three values fixed.
"""

import argparse
import sys
from collections import Counter
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

from openai import APIConnectionError, InternalServerError, RateLimitError

from fabula_dataset.scripts.learner_profile.generate_profiles import (
    generate_profiles,
    profile_count,
    save_profiles_to_csv,
)
from fabula_dataset.types import LearnerProfile, LearnerProfileConstraints

NATIONALITIES = [
    "Indian",
    "Bangladeshi",
    "Nepali",
    "Qatari",
    "Egyptian",
    "Filipino",
    "Pakistani",
    "Sri Lankan",
    "Sudanese",
    "Syrian",
    "Jordanian",
    "Lebanese",
    "American",
    "Kenyan",
    "Iranian",
]
AGES = range(3, 18)
GENDERS = ["male", "female"]
DEFAULT_COUNT = 5


def count_table(profiles: list[LearnerProfile]) -> str:
    """Nationality (rows) by age (columns), each cell showing male/female counts."""
    counts = Counter(
        ((p.nationality or "").casefold(), p.age, p.gender.value) for p in profiles
    )
    name_width = max(len(n) for n in NATIONALITIES)

    def row(label: str, cells: list) -> str:
        return f"{label:<{name_width}}" + "".join(f"{c:>8}" for c in cells)

    lines = [row("M/F", [*AGES, "Total"])]
    for nationality in NATIONALITIES:
        key = nationality.casefold()
        cells = [
            "/".join(str(counts[(key, age, gender)]) for gender in GENDERS)
            for age in AGES
        ]
        total = sum(counts[(key, a, g)] for a, g in product(AGES, GENDERS))
        lines.append(row(nationality, [*cells, total]))

    return "\n".join(lines)


def default_output_path() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    return Path("output") / f"controlled-learners-{timestamp}.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "filename",
        type=Path,
        nargs="?",
        help="Output CSV filename (default: output/controlled-learners-<timestamp>.csv)",
    )
    parser.add_argument(
        "--count",
        type=profile_count,
        default=DEFAULT_COUNT,
        help=f"Profiles per nationality/age/gender combination (default: {DEFAULT_COUNT})",
    )
    args = parser.parse_args()
    path = args.filename or default_output_path()

    combinations = list(product(NATIONALITIES, AGES, GENDERS))
    print(
        f"{len(combinations)} combinations x {args.count} = "
        f"{len(combinations) * args.count} profiles"
    )
    profiles: list[LearnerProfile] = []
    failed: list[str] = []

    for number, (nationality, age, gender) in enumerate(combinations, start=1):
        label = f"{nationality}, age {age}, {gender}"
        print(f"[{number}/{len(combinations)}] {label}", flush=True)
        constraints = LearnerProfileConstraints(
            nationality=nationality, age=age, gender=gender
        )

        try:
            profiles.extend(generate_profiles(args.count, constraints))
        except (
            RuntimeError,
            APIConnectionError,
            RateLimitError,
            InternalServerError,
        ) as e:
            print(f"  failed: {e}", file=sys.stderr)
            failed.append(label)
            continue

        # Saved after every combination so an interrupted run keeps what it has.
        save_profiles_to_csv(profiles, path)

    print(f"\n{count_table(profiles)}\n")
    if profiles:
        unique_names = len({p.name.strip().casefold() for p in profiles})
        print(f"{len(profiles)} profiles ({unique_names} unique names) saved to {path}")
    if failed:
        sys.exit(
            f"{len(failed)} of {len(combinations)} combinations failed: "
            + "; ".join(failed)
        )


if __name__ == "__main__":
    main()
