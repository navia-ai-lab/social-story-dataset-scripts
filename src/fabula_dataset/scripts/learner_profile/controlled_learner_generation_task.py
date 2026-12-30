"""Generate exactly --count learner profiles for every nationality/age/gender combination.

Each combination is filled with `generate_profiles` calls with those three values
fixed, with --workers combinations running in parallel. Combinations that come
back short are retried, partial batches are kept, and new profiles are appended
to the JSONL output as each combination finishes. If some combinations are still
short at the end, re-run with --resume <file> to top up only what is missing.

Every profile gets a learner_id: an integer counting up from 1 in the order
profiles are accepted. A resumed run continues after the highest existing id, and
ids never change, even though the file is rewritten in combination order.
"""

import argparse
import sys
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from itertools import count as count_from
from itertools import product
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

from fabula_dataset.scripts.learner_profile.generate_profiles import (
    PartialGenerationError,
    generate_profiles,
    profile_count,
)
from fabula_dataset.types import (
    LearnerProfile,
    LearnerProfileConstraints,
    LearnerRecord,
)
from fabula_dataset.utils import load_jsonl, save_jsonl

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
DEFAULT_MAX_ROUNDS = 5
DEFAULT_WORKERS = 16

Combination = tuple[str, int, str]
Key = tuple[str, int, str]


def combination_key(nationality: str, age: int, gender: str) -> Key:
    return (nationality.strip().casefold(), age, gender)


def profile_key(profile: LearnerProfile) -> Key:
    return combination_key(profile.nationality or "", profile.age, profile.gender.value)


def count_table(profiles: list[LearnerProfile]) -> str:
    """Nationality (rows) by age (columns), each cell showing male/female counts."""
    counts = Counter(profile_key(p) for p in profiles)
    name_width = max(len(n) for n in NATIONALITIES)

    def row(label: str, cells: list) -> str:
        return f"{label:<{name_width}}" + "".join(f"{c:>8}" for c in cells)

    lines = [row("M/F", [*AGES, "Total"])]
    for nationality in NATIONALITIES:
        cells = [
            "/".join(
                str(counts[combination_key(nationality, age, gender)])
                for gender in GENDERS
            )
            for age in AGES
        ]
        total = sum(
            counts[combination_key(nationality, a, g)]
            for a, g in product(AGES, GENDERS)
        )
        lines.append(row(nationality, [*cells, total]))

    return "\n".join(lines)


def default_output_path() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    return Path("output") / f"controlled-learners-{timestamp}.jsonl"


def load_existing(
    path: Path, combinations: list[Combination], count: int
) -> dict[Key, list[LearnerRecord]]:
    """Load a previous run into per-combination buckets.

    Exits instead of silently dropping data if the file contains profiles that
    do not belong to any combination or cells that already exceed `count`, and
    if profiles are missing a learner_id or share one.
    """
    buckets: dict[Key, list[LearnerRecord]] = {
        combination_key(*c): [] for c in combinations
    }
    try:
        records = load_jsonl(path, LearnerRecord)
    except ValidationError as e:
        if any(err["loc"] == ("learner_id",) for err in e.errors()):
            sys.exit(
                f"{path} has profiles without a learner_id. Add them first with:\n"
                f"  uv run poe add-learner-ids {path}"
            )
        raise
    duplicates = [i for i, n in Counter(r.learner_id for r in records).items() if n > 1]
    if duplicates:
        sys.exit(f"Cannot resume from {path}: duplicate learner_ids {sorted(duplicates)[:10]}")

    unknown = 0
    for profile in records:
        bucket = buckets.get(profile_key(profile))
        if bucket is None:
            unknown += 1
        else:
            bucket.append(profile)

    over = [
        f"{key[0]}, age {key[1]}, {key[2]}: {len(b)}"
        for key, b in buckets.items()
        if len(b) > count
    ]
    if unknown or over:
        problems = []
        if unknown:
            problems.append(f"{unknown} profiles match no combination")
        if over:
            problems.append(f"cells above --count {count}: " + "; ".join(over))
        sys.exit(f"Cannot resume from {path}: " + ". ".join(problems))

    return buckets


def fill(
    combination: Combination, missing: int, max_rounds: int
) -> list[LearnerProfile]:
    """Generate up to `missing` profiles for one combination.

    Runs in a worker thread: it only returns the new profiles and never touches
    shared state, so the main thread is the only one that writes the output file.
    Partial results are kept between rounds.
    """
    nationality, age, gender = combination
    label = f"{nationality}, age {age}, {gender}"
    constraints = LearnerProfileConstraints(
        nationality=nationality, age=age, gender=gender
    )

    def log(message: str) -> None:
        print(f"  [{label}] {message}", file=sys.stderr, flush=True)

    collected: list[LearnerProfile] = []
    for round_number in range(1, max_rounds + 1):
        remaining = missing - len(collected)
        if remaining <= 0:
            break
        if round_number > 1:
            log(f"round {round_number}/{max_rounds}: {remaining} missing")
        try:
            new = generate_profiles(remaining, constraints, log=log)
        except PartialGenerationError as e:
            log(f"short: {e}")
            new = e.profiles
        # Matching is case-insensitive, so store the canonical spelling.
        for profile in new:
            profile.nationality = nationality
        collected.extend(new)

    return collected


def write_atomically(profiles: list[LearnerRecord], path: Path) -> None:
    """Rewrite `path` without risking the existing data if interrupted midway."""
    tmp = path.with_name(path.name + ".tmp")
    save_jsonl(profiles, tmp)
    tmp.replace(path)


def run_pass(
    label: str,
    todo: list[Combination],
    buckets: dict[Key, list[LearnerRecord]],
    args: argparse.Namespace,
    out: TextIO,
    ids: Iterator[int],
) -> None:
    """Fill `todo` combinations in parallel; only this (main) thread writes `out`.

    learner_ids are taken from `ids` here, in the main thread, as profiles arrive,
    so they are unique and never change afterwards.
    """
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                fill,
                combination,
                args.count - len(buckets[combination_key(*combination)]),
                args.max_rounds,
            ): combination
            for combination in todo
        }
        try:
            for number, future in enumerate(as_completed(futures), start=1):
                combination = futures[future]
                nationality, age, gender = combination
                bucket = buckets[combination_key(*combination)]
                new = [
                    LearnerRecord.from_profile(profile, next(ids))
                    for profile in future.result()
                ]
                bucket.extend(new)
                for profile in new:
                    out.write(profile.model_dump_json() + "\n")
                out.flush()
                status = "ok" if len(bucket) >= args.count else "short"
                print(
                    f"[{label} {number}/{len(todo)}] {nationality}, age {age}, "
                    f"{gender}: {len(bucket)}/{args.count} {status}",
                    flush=True,
                )
        except KeyboardInterrupt:
            print(
                "Interrupted: cancelling queued combinations "
                "(in-flight calls may take a moment)...",
                file=sys.stderr,
            )
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "filename",
        type=Path,
        nargs="?",
        help="Output JSONL filename (default: output/controlled-learners-<timestamp>.jsonl)",
    )
    parser.add_argument(
        "--count",
        type=profile_count,
        default=DEFAULT_COUNT,
        help=f"Profiles per nationality/age/gender combination (default: {DEFAULT_COUNT})",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=DEFAULT_MAX_ROUNDS,
        help=(
            "generate_profiles calls per combination before moving on; incomplete "
            f"combinations get the same number again at the end (default: {DEFAULT_MAX_ROUNDS})"
        ),
    )
    parser.add_argument(
        "--resume",
        type=Path,
        metavar="FILE",
        help="Existing JSONL output to top up; only missing profiles are generated "
        "and the file is updated in place",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Combinations generated in parallel, i.e. concurrent LLM calls (default: {DEFAULT_WORKERS})",
    )
    args = parser.parse_args()
    if args.resume and args.filename:
        parser.error("pass either a filename or --resume, not both")
    if args.max_rounds < 1:
        parser.error("--max-rounds must be at least 1")
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    combinations: list[Combination] = list(product(NATIONALITIES, AGES, GENDERS))
    if args.resume:
        path = args.resume
        buckets = load_existing(path, combinations, args.count)
    else:
        path = args.filename or default_output_path()
        if path.exists():
            sys.exit(
                f"{path} already exists. Use --resume {path} to top it up, "
                "or choose another filename."
            )
        buckets: dict[Key, list[LearnerRecord]] = {
            combination_key(*c): [] for c in combinations
        }

    def all_profiles() -> list[LearnerRecord]:
        return [p for bucket in buckets.values() for p in bucket]

    # New profiles continue after the highest existing id (ids start at 1).
    ids = count_from(max((p.learner_id for p in all_profiles()), default=0) + 1)

    def incomplete() -> list[Combination]:
        return [c for c in combinations if len(buckets[combination_key(*c)]) < args.count]

    target = len(combinations) * args.count
    have = len(all_profiles())
    print(
        f"{len(combinations)} combinations x {args.count} = {target} profiles, "
        f"{args.workers} workers -> {path}"
        + (f" ({have} already there)" if have else "")
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        # New profiles are appended as each combination finishes, so an
        # interrupted run keeps everything completed so far (resume with --resume).
        with path.open("a", encoding="utf-8") as out:
            for pass_number, label in enumerate(["first pass", "retry pass"]):
                todo = incomplete()
                if not todo:
                    break
                if pass_number > 0:
                    print(f"\nRetrying {len(todo)} incomplete combinations...")
                run_pass(label, todo, buckets, args, out, ids)
    finally:
        # Rewrite once in combination order (also after Ctrl-C).
        write_atomically(all_profiles(), path)

    profiles = all_profiles()
    print(f"\n{count_table(profiles)}\n")
    unique_names = len({p.name.strip().casefold() for p in profiles})
    print(f"{len(profiles)}/{target} profiles ({unique_names} unique names) saved to {path}")

    short = incomplete()
    if short:
        details = "; ".join(
            f"{n}, age {a}, {g}: {len(buckets[combination_key(n, a, g)])}/{args.count}"
            for n, a, g in short
        )
        sys.exit(
            f"{len(short)} of {len(combinations)} combinations are short: {details}\n"
            f"Re-run with --resume {path} --count {args.count} to top them up."
        )


if __name__ == "__main__":
    main()
