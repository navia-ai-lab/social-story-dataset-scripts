"""Build validated scenario seeds (story target x setting x partner).

Pipeline (each stage caches its verdicts as JSONL, so re-running resumes where it stopped):
  1. Pair checks, batched:
       target x setting   one call per target  (all settings)
       target x partner   one call per target  (all partners)
       setting x partner  one call per setting (all partners)
  2. Candidates: every triple whose three pairs were all judged valid or needs_review.
  3. Final check on the candidates, batched per target.
  4. Output: seeds judged valid or needs_review (the latter flagged for therapist review).

Example:
  python -m fabula_dataset.scripts.social_stories.create_scenarios.generate_scenario_seeds \
      --targets ST-ASK-02,ST-SAF-04     # pilot on a couple of targets first
"""

import argparse
import hashlib
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import batched
from pathlib import Path
from typing import get_args

from fabula_dataset.scripts.social_stories.create_scenarios.seed_checks import (
    SETTING_PARTNER_TASK,
    TARGET_PARTNER_TASK,
    TARGET_SETTING_TASK,
    TRIPLE_TASK,
    ItemVerdict,
    LLMModel,
    build_header,
    check_batch,
    describe_target,
    target_notes,
)
from fabula_dataset.scripts.social_stories.create_scenarios.types import (
    Seed,
    StoryTarget,
    Taxonomy,
)
from fabula_dataset.scripts.social_stories.create_scenarios.utils import load_taxonomy
from fabula_dataset.utils import save_jsonl

PASSING = {"valid", "needs_review"}

Job = tuple[str, list[tuple[tuple[str, ...], str]], str]


def read_cache(path: Path, key_fields: tuple[str, ...]) -> dict[tuple[str, ...], dict]:
    cache: dict[tuple[str, ...], dict] = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    cache[tuple(row[k] for k in key_fields)] = row
    return cache


def run_jobs(
    jobs: list[Job],
    cache_path: Path,
    key_fields: tuple[str, ...],
    model: LLMModel,
    workers: int,
) -> dict[tuple[str, ...], dict]:
    """Run batched checks for every item not already in the cache; append results as they arrive."""
    cache = read_cache(cache_path, key_fields)
    todo: list[Job] = []
    for header, items, label in jobs:
        missing = [(key, text) for key, text in items if key not in cache]
        if missing:
            todo.append((header, missing, label))
    total = sum(len(items) for _, items, _ in todo)
    print(
        f"{cache_path.name}: {len(cache)} cached, {total} to check in {len(todo)} call(s)"
    )
    if not todo:
        return cache

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        cache_path.open("a", encoding="utf-8") as out,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        futures = [
            pool.submit(check_batch, header, items, label, model)
            for header, items, label in todo
        ]
        for done, future in enumerate(as_completed(futures), start=1):
            verdicts: dict[tuple[str, ...], ItemVerdict] = future.result()
            for key, verdict in verdicts.items():
                row = dict(zip(key_fields, key)) | verdict.model_dump(
                    exclude={"item_id"}
                )
                cache[key] = row
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"  [{done}/{len(todo)}] {len(verdicts)} verdict(s)")
    return cache


def require_complete(
    cache: dict[tuple[str, ...], dict], keys: list[tuple[str, ...]], name: str
) -> None:
    missing = [k for k in keys if k not in cache]
    if missing:
        raise SystemExit(
            f"{len(missing)} {name} check(s) have no verdict yet (e.g. {missing[0]}). "
            "Re-run the script to retry them."
        )


def passes(cache: dict[tuple[str, ...], dict], key: tuple[str, ...]) -> bool:
    return cache[key]["verdict"] in PASSING


def pair_checks(
    taxonomy: Taxonomy,
    targets: list[StoryTarget],
    out_dir: Path,
    model: LLMModel,
    workers: int,
    batch_size: int,
) -> Callable[[StoryTarget, str, str], bool]:
    settings = taxonomy.seed_vocab.settings
    partners = taxonomy.seed_vocab.partners

    def target_jobs(task: str, values: list[str], label: str) -> list[Job]:
        jobs: list[Job] = []
        for t in targets:
            header = build_header(task, describe_target(t, taxonomy), with_safety=True)
            items = [((t.id, v), v) for v in values]
            jobs += [
                (header, list(chunk), label) for chunk in batched(items, batch_size)
            ]
        return jobs

    ts = run_jobs(
        target_jobs(TARGET_SETTING_TASK, settings, "setting"),
        out_dir / "target_setting.jsonl",
        ("target_id", "setting"),
        model,
        workers,
    )
    tp = run_jobs(
        target_jobs(TARGET_PARTNER_TASK, partners, "partner"),
        out_dir / "target_partner.jsonl",
        ("target_id", "partner"),
        model,
        workers,
    )
    sp_jobs: list[Job] = []
    for s in settings:
        header = build_header(
            SETTING_PARTNER_TASK, f"## Setting\n- {s}\n", with_safety=False
        )
        items = [((s, p), p) for p in partners]
        sp_jobs += [
            (header, list(chunk), "partner") for chunk in batched(items, batch_size)
        ]
    sp = run_jobs(
        sp_jobs,
        out_dir / "setting_partner.jsonl",
        ("setting", "partner"),
        model,
        workers,
    )

    require_complete(
        ts, [(t.id, s) for t in targets for s in settings], "target x setting"
    )
    require_complete(
        tp, [(t.id, p) for t in targets for p in partners], "target x partner"
    )
    require_complete(
        sp, [(s, p) for s in settings for p in partners], "setting x partner"
    )

    def triple_passes(t: StoryTarget, s: str, p: str) -> bool:
        return passes(ts, (t.id, s)) and passes(tp, (t.id, p)) and passes(sp, (s, p))

    return triple_passes


def seed_id(target_id: str, setting: str, partner: str) -> str:
    digest = hashlib.sha1(f"{setting}\x1f{partner}".encode()).hexdigest()[:8]
    return f"{target_id}-{digest}"


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument(
        "--taxonomy", type=Path, default=Path("datasets/skill_taxonomy.yaml")
    )
    parser.add_argument("--checks-dir", type=Path, default=Path("output/seed_checks"))
    parser.add_argument(
        "--out", type=Path, default=Path("datasets/scenario_seeds.jsonl")
    )
    parser.add_argument("--model", choices=get_args(LLMModel), default="fanar-gemini")
    parser.add_argument("--workers", type=int, default=4, help="parallel LLM calls")
    parser.add_argument("--pair-batch-size", type=int, default=20)
    parser.add_argument("--final-batch-size", type=int, default=25)
    parser.add_argument(
        "--targets",
        help="comma-separated story target ids to limit the run to (for pilots)",
    )
    args = parser.parse_args()

    taxonomy = load_taxonomy(args.taxonomy)
    targets = taxonomy.story_targets
    if args.targets:
        wanted = {t.strip() for t in args.targets.split(",")}
        unknown = wanted - {t.id for t in targets}
        if unknown:
            raise SystemExit(
                f"Unknown story target id(s): {', '.join(sorted(unknown))}"
            )
        targets = [t for t in targets if t.id in wanted]

    # Stage 1: pair checks.
    triple_passes = pair_checks(
        taxonomy,
        targets,
        args.checks_dir,
        args.model,
        args.workers,
        args.pair_batch_size,
    )

    # Stage 2: candidate triples.
    candidates = [
        (t, s, p)
        for t in targets
        for s in taxonomy.seed_vocab.settings
        for p in taxonomy.seed_vocab.partners
        if triple_passes(t, s, p)
    ]
    total = (
        len(targets)
        * len(taxonomy.seed_vocab.settings)
        * len(taxonomy.seed_vocab.partners)
    )
    print(f"candidates: {len(candidates)} of {total} triples passed all pair checks")

    # Stage 3: final check, batched per target so each prompt describes one target.
    final_jobs: list[Job] = []
    for t in targets:
        items = [
            ((t.id, s, p), f"setting: {s} | partner: {p}")
            for tt, s, p in candidates
            if tt.id == t.id
        ]
        if not items:
            continue
        header = build_header(
            TRIPLE_TASK, describe_target(t, taxonomy), with_safety=True
        )
        final_jobs += [
            (header, list(chunk), "combination")
            for chunk in batched(items, args.final_batch_size)
        ]
    final = run_jobs(
        final_jobs,
        args.checks_dir / "final.jsonl",
        ("target_id", "setting", "partner"),
        args.model,
        args.workers,
    )
    require_complete(final, [(t.id, s, p) for t, s, p in candidates], "final")

    # Stage 4: write the seeds that passed.
    seeds: list[Seed] = []
    for t, s, p in candidates:
        verdict = final[(t.id, s, p)]
        if verdict["verdict"] not in PASSING:
            continue
        needs_review = verdict["verdict"] == "needs_review"
        seeds.append(
            Seed(
                id=seed_id(t.id, s, p),
                story_target_id=t.id,
                setting=s,
                partner=p,
                min_age=t.min_age,
                max_age=t.max_age,
                notes=target_notes(t, taxonomy),
                needs_review=needs_review,
                review_reason=verdict["reason"] if needs_review else None,
            )
        )
    save_jsonl(seeds, args.out)
    flagged = sum(s.needs_review for s in seeds)
    print(f"wrote {len(seeds)} seeds ({flagged} flagged needs_review) to {args.out}")


if __name__ == "__main__":
    main()
