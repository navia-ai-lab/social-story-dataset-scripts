import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pydantic import BaseModel

from fabula_dataset.scripts.social_stories.create_scenarios.seed_checks import (
    target_notes,
)
from fabula_dataset.scripts.social_stories.create_scenarios.types import (
    Scenario,
    Seed,
    StoryTarget,
    Taxonomy,
)
from fabula_dataset.scripts.social_stories.create_scenarios.utils import load_taxonomy
from fabula_dataset.utils import load_jsonl
from fabula_dataset.wrapper import call_llm

SEED_TO_SCENARIO_PROMPT = """\
You are an experienced speech-language therapist helping build a dataset of social stories for
autistic children and teenagers aged 3-17.

Every story is built from a SEED with three parts:
- STORY TARGET: the skill or situation the story teaches,
- SETTING: where the story takes place,
- PARTNER: the main other person in the story.

Your job is to turn the seed below into ONE concrete SCENARIO. A later step combines the scenario
with one child's profile (name, age, family, caregivers, languages, culture, communication method,
sensory needs, interests) and writes a personalised social story from it. So the scenario must
describe the situation clearly, but must NOT assume anything about the specific child.

## Seed
- Story target: {target_name}
- Group: {group}
- Skills it teaches: {skills}
- Age range: {min_age}-{max_age}
- Setting: {setting}
- Partner: {partner}
- Notes: {notes}
- Review note: {review_reason}

## What to write

1. request: one or two sentences, written the way a parent, caregiver or therapist would ask for
   this story, e.g. "My child gets upset when the bus is late. Can you write a story about waiting
   for the bus?" Plain, natural language, no jargon, no slots, no child's name.

2. scenario_prompt: 3-5 sentences describing the situation for the story writer:
   - what is happening, where, and who is there,
   - the moment that is hard for the child (what changes, what they have to wait for, what they
     are asked to do),
   - what the child can do, phrased positively, with more than one option where possible,
   - why it helps, or how the partner might think or feel (a perspective the story should include).
   Write it about "the child", in the third person. The story target must be the main point of the
   scene, and the given setting and partner must play a real role in it.

3. slots_used: every placeholder that appears in scenario_prompt, e.g. ["{{transport}}"].

4. review_flags: short notes for a therapist about anything sensitive or uncertain, such as body
   safety, intimate care, emergencies, puberty, strangers, or a review note above. Empty list if
   there is nothing to flag.

## Placeholders
Anything that depends on the child's culture, country, religion or family is written as a
placeholder in braces and filled from the profile later. Use only these:
- {{child_name}}: the child,
- {{partner_name}}: the partner, when the profile can name them (a family member or caregiver),
- {{greeting}}: how people greet each other,
- {{family_meal}}, {{snack}}: specific foods,
- {{celebration}}: a celebration or festival,
- {{transport}}: a way of travelling,
- {{place_of_worship}}: a place of worship,
- {{emergency_number}}: the local emergency number.
Keep any placeholder that already appears in the seed. Do not invent new placeholders.

## Rules
- Neutral by default: no named religions, countries, holidays, currencies, brands, weather or
  seasons, and no culture-specific foods or customs, except through placeholders.
- Avoid assuming a Western household. Extended families, domestic helpers or nannies, shared
  bedrooms, multilingual homes, and travelling by car, minibus or on foot are all normal.
- Never make eye contact, speaking out loud, or "calming down quickly" a requirement. Gesture,
  pictures and AAC count as communication. Describe what the child CAN do, not what they must not do.
- Fit the whole age range: no situations only a toddler or only a teenager would face, unless the
  range is that narrow.
- Safety: never show the child going somewhere alone with, or obeying, an unknown adult. Intimate
  care only with parents, close family who normally care for the child, nannies, or medical staff.
- Describe the situation only. Do not write the story itself, a title, or dialogue longer than one
  short line.
"""

ATTEMPTS = 3
SEEDS_PATH = Path("datasets/scenario_seeds.jsonl")
TAXONOMY_PATH = Path("datasets/skill_taxonomy.yaml")
OUT_PATH = Path("output/scenarios.jsonl")


class ScenarioResponse(BaseModel):
    request: str
    scenario_prompt: str
    slots_used: list[str]
    review_flags: list[str]


def generate(prompt: str) -> ScenarioResponse | None:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            draft = call_llm(prompt, "fanar-gemini", ScenarioResponse)
        except Exception as e:
            print(f"  attempt {attempt}/{ATTEMPTS} failed: {type(e).__name__}: {e}")
            continue
        if isinstance(draft, ScenarioResponse):
            return draft
    return None


def build_prompt(
    seed: Seed,
    taxonomy: Taxonomy,
    targets: dict[str, StoryTarget],
    skill_names: dict[str, str],
) -> str:
    target = targets.get(seed.story_target_id)
    if target is None:
        raise SystemExit(f"seed {seed.id}: unknown story target {seed.story_target_id}")

    skill_ids = target.assessment_skills.core + target.assessment_skills.supporting
    return SEED_TO_SCENARIO_PROMPT.format(
        target_name=target.name,
        group=target.group,
        skills="; ".join(skill_names[s] for s in skill_ids if s in skill_names)
        or "not specified",
        min_age=seed.min_age,
        max_age=seed.max_age,
        setting=seed.setting,
        partner=seed.partner or "none",
        notes=seed.notes or target_notes(target, taxonomy) or "none",
        review_reason=seed.review_reason or "none",
    )


def drop_partial_last_line(path: Path) -> None:
    """Truncate a half-written last line (from a killed run) so appends start on a fresh line."""
    if not path.exists():
        return
    with path.open("rb+") as f:
        data = f.read()
        if data and not data.endswith(b"\n"):
            cut = data.rfind(b"\n") + 1  # 0 if the file has no complete line at all
            print(f"dropping half-written last line in {path} ({len(data) - cut} bytes)")
            f.truncate(cut)


def read_done(path: Path) -> set[str]:
    """Seed ids that already have a scenario."""
    done: set[str] = set()
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["seed_id"])
                except (json.JSONDecodeError, KeyError):
                    pass
    return done


def main():
    parser = argparse.ArgumentParser(description="Generate scenarios from validated seeds.")
    parser.add_argument("--workers", type=int, default=8, help="parallel LLM calls")
    args = parser.parse_args()

    seeds = load_jsonl(SEEDS_PATH, Seed)
    taxonomy = load_taxonomy(TAXONOMY_PATH)
    skill_names = {s.id: s.name for s in taxonomy.assessment_skills}
    targets = {t.id: t for t in taxonomy.story_targets}

    drop_partial_last_line(OUT_PATH)
    done = read_done(OUT_PATH)
    todo = [s for s in seeds if s.id not in done]
    # Build every prompt up front so a seed/taxonomy mismatch fails before any API call.
    prompts = {s.id: build_prompt(s, taxonomy, targets, skill_names) for s in todo}
    print(f"{len(done)} done, {len(todo)} to go, {args.workers} workers")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with (
        OUT_PATH.open("a", encoding="utf-8") as out,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        futures = {pool.submit(generate, prompts[s.id]): s for s in todo}
        try:
            for i, future in enumerate(as_completed(futures), start=1):
                seed = futures[future]
                response = future.result()
                if response is None:
                    failed += 1
                    print(
                        f"[{i}/{len(todo)}] {seed.id}: no scenario, will retry on the next run"
                    )
                    continue

                scenario = Scenario(
                    id=f"SC-{seed.id}", seed_id=seed.id, **response.model_dump()
                )
                # Only the main thread writes, so lines never interleave.
                out.write(scenario.model_dump_json() + "\n")
                out.flush()
                print(f"[{i}/{len(todo)}] {seed.id}: ok")
        except KeyboardInterrupt:
            print("Interrupted: cancelling queued calls (in-flight ones may take a moment)...")
            pool.shutdown(wait=False, cancel_futures=True)
            raise

    print(f"finished: {len(todo) - failed} written, {failed} failed (re-run to retry them)")


if __name__ == "__main__":
    main()
